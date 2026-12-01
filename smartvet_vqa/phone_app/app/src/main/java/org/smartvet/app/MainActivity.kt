package org.smartvet.app

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.provider.Settings
import android.text.InputType
import android.text.TextUtils
import android.text.util.Linkify
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.FileProvider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream
import kotlin.concurrent.thread

/** SmartVet app: ChatGPT-style screen. Sidebar (chats, answer style, chat AI, photo check mode, tools, update);
 *  chat with ready questions, typed questions (on-phone AI from fact cards) and photos (📎 -> photo model). Offline;
 *  internet only for "Check for update". */
class MainActivity : Activity() {
    private val prefs by lazy { getSharedPreferences("smartvet", MODE_PRIVATE) }
    private val packDir by lazy { File(filesDir, "pack") }
    private val histDir by lazy { File(filesDir, "history").apply { mkdirs() } }      // app storage (not cache: Android may clear cache)
    private val camFile by lazy { File(cacheDir, "cam/photo.jpg").apply { parentFile?.mkdirs() } }
    private lateinit var cards: Cards
    private var pack: Pack? = null
    private var pipe: Pipeline? = null
    private val gateDir by lazy { File(filesDir, "gate") }       // species gate pack (gate_pack_v1.zip, notebook 07i), optional
    private var gatePack: GatePack? = null
    private var gateModel: SpeciesGate? = null
    private val lock = Any()
    @Volatile private var busy = false
    private var onBack: (() -> Unit)? = null
    private var lastReport = ""
    private var cur: JSONObject? = null                 // the open chat
    private var onPhoto: ((Uri) -> Unit)? = null        // set by the open chat: where a picked photo goes
    private var drawerOpen = false

    private var role: String
        get() = prefs.getString("role", "") ?: ""
        set(v) { prefs.edit().putString("role", v).apply() }
    private var mode: String
        get() = prefs.getString("mode", "") ?: ""
        set(v) { prefs.edit().putString("mode", v).apply() }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        cards = loadCards()
        pack = runCatching { Pack.find(packDir) }.getOrNull()
        gatePack = runCatching { GatePack.find(gateDir) }.getOrNull()
        if (role.isEmpty()) showRole() else openLast()
    }

    /** Fact cards: the downloaded cards.json if its version is higher than the one inside the APK. */
    private fun loadCards(): Cards {
        val inApk = assets.open("cards.json").bufferedReader().readText()
        val f = File(filesDir, "cards.json")
        val dl = if (f.exists()) runCatching { f.readText().also { Cards(it) } }.getOrNull() else null
        return Cards(if (dl != null && Cards.version(dl) > Cards.version(inApk)) dl else inApk)
    }

    // ---------------------------------------------------------------- small UI helpers (no blue anywhere)
    private val INK = Color.parseColor("#212121"); private val BROWN = Color.parseColor("#5D4037")
    private val GREEN = Color.parseColor("#2E7D32"); private val RED = Color.parseColor("#C62828")
    private val ORANGE = Color.parseColor("#E65100"); private val GREY = Color.parseColor("#616161")
    private val PAPER = Color.parseColor("#FAF7F2"); private val SAND = Color.parseColor("#F1E9E1")

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun screen(title: String, back: (() -> Unit)?, build: LinearLayout.() -> Unit) {
        onBack = back; onPhoto = null
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(16), dp(16), dp(16), dp(24)) }
        col.addView(text(title, 22f, bold = true, color = BROWN))
        col.build()
        setContentView(ScrollView(this).apply { setBackgroundColor(PAPER); addView(col) })
    }
    private fun text(s: String, size: Float = 16f, bold: Boolean = false, color: Int = INK) = TextView(this).apply {
        text = s; textSize = size; setTextColor(color); if (bold) setTypeface(typeface, Typeface.BOLD)
        setPadding(0, dp(6), 0, dp(6)); setTextIsSelectable(false)
    }
    private fun LinearLayout.btn(label: String, color: Int = BROWN, f: () -> Unit) = Button(this@MainActivity).apply {
        text = label; isAllCaps = false; textSize = 16f; setTextColor(Color.WHITE)
        background = GradientDrawable().apply { setColor(color); cornerRadius = dp(10).toFloat() }
        setOnClickListener { if (!busy) f() }
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(8) }
    }.also { addView(it) }
    private fun pill(label: String, selected: Boolean, f: () -> Unit) = Button(this).apply {
        text = label; isAllCaps = false; textSize = 14f; setTextColor(if (selected) Color.WHITE else BROWN)
        minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0; setPadding(dp(14), dp(8), dp(14), dp(8))
        background = GradientDrawable().apply { setColor(if (selected) BROWN else Color.WHITE); setStroke(dp(1), BROWN); cornerRadius = dp(18).toFloat() }
        setOnClickListener { f() }
    }
    /** A sideways-scrolling row of pills; the selected key is filled. */
    private fun LinearLayout.choice(items: List<Pair<String, String>>, selected: String, f: (String) -> Unit) {
        val row = LinearLayout(this@MainActivity).apply { orientation = LinearLayout.HORIZONTAL }
        for ((k, lab) in items) row.addView(pill(lab, k == selected) { f(k) },
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { rightMargin = dp(6); topMargin = dp(4) })
        addView(HorizontalScrollView(this@MainActivity).apply { isHorizontalScrollBarEnabled = false; addView(row) })
    }
    private fun box(color: Int, vararg views: View) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(dp(14), dp(10), dp(14), dp(10))
        background = GradientDrawable().apply { setColor(color); cornerRadius = dp(12).toFloat() }
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(10) }
        views.forEach { addView(it) }
    }
    private fun iconBtn(label: String, f: () -> Unit) = Button(this).apply {
        text = label; textSize = 22f; isAllCaps = false; setTextColor(BROWN); background = null
        minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0; setPadding(dp(12), dp(4), dp(12), dp(4))
        setOnClickListener { f() }
    }
    private fun section(parent: LinearLayout, s: String) = parent.addView(text(s.uppercase(), 12f, bold = true, color = GREY).apply { setPadding(0, dp(16), 0, dp(2)) })
    private fun ui(f: () -> Unit) = runOnUiThread(f)
    private fun toast(s: String) = ui { android.widget.Toast.makeText(this, s, android.widget.Toast.LENGTH_LONG).show() }
    private fun hideKeyboard(v: View) = (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager).hideSoftInputFromWindow(v.windowToken, 0)

    /** Photo decoded small enough for the screen. */
    private fun thumb(f: File, maxPx: Int): Bitmap? {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }; BitmapFactory.decodeFile(f.path, o)
        if (o.outWidth <= 0) return null
        var s = 1; while (maxOf(o.outWidth, o.outHeight) / (s * 2) >= maxPx) s *= 2
        return BitmapFactory.decodeFile(f.path, BitmapFactory.Options().apply { inSampleSize = s })
    }
    /** Photo with the animal box (yellow) drawn on it, at screen size. */
    private fun photoWithBox(name: String, b: JSONArray?, maxPx: Int): Bitmap? {
        val f = File(histDir, name)
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }; BitmapFactory.decodeFile(f.path, o)
        val t = thumb(f, maxPx) ?: return null
        if (b == null || o.outWidth <= 0) return t
        val m = t.copy(Bitmap.Config.ARGB_8888, true); val k = m.width.toFloat() / o.outWidth
        val p = Paint().apply { style = Paint.Style.STROKE; strokeWidth = maxOf(3f, m.width / 120f); color = Color.parseColor("#FFC107") }
        Canvas(m).drawRect(b.getInt(0) * k, b.getInt(1) * k, b.getInt(2) * k, b.getInt(3) * k, p)
        return m
    }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() { val b = onBack; if (b != null && !busy) b() else if (!busy) super.onBackPressed() }

    // ---------------------------------------------------------------- labels
    private fun label(d: String): Pair<String, Int> = when (d) {
        "Healthy" -> "LOOKS HEALTHY" to GREEN
        "FMD" -> "POSSIBLE FMD (foot-and-mouth disease)" to RED
        "LSD" -> "POSSIBLE LUMPY SKIN DISEASE" to RED
        "refer" -> "REFER TO A VET" to ORANGE
        "none" -> "NO PHOTO YET" to GREY
        else -> "PLEASE TAKE A NEW PHOTO" to GREY
    }
    private fun short(d: String): String = when (d) {
        "Healthy" -> "looks healthy"; "FMD" -> "possible FMD"; "LSD" -> "possible LSD"; "refer" -> "refer to a vet"
        "none" -> "no photo"; else -> "new photo needed"
    }
    private fun resultText(m: JSONObject): String = when (m.optString("reason")) {
        "not_cattle" -> "This does not look like cattle (I see: ${m.optString("seen")}). The photo model only knows FMD, lumpy skin " +
            "disease and healthy cattle, so it was not used. Please send a photo of the cow: the whole animal, or a close-up of " +
            "the mouth, feet or skin."
        "not_animal" -> "This does not look like a cattle photo I can check (it looks like: ${seenName(m.optString("seen"))}). " +
            "The disease model was not used. Please send a clear photo of the cow: the whole animal, or a close-up of the mouth, feet or skin."
        "not_supported" -> "This looks like ${seenName(m.optString("seen"))}. The app can only check cattle for now, so the disease model " +
            "was not used. If this is a cow, take the photo again, closer and in good light."
        "too_small" -> "The photo is too small. Use the main camera at full size."
        else -> if (m.has("box")) "Animal found - checked the area in the yellow box." else
            "No whole animal found - checked the whole photo (fine for close-ups of mouth, feet or skin)."
    }.let { t -> if (m.optString("warning") == "buffalo") "$t\nThis looks like a buffalo. The model was trained on cattle photos, so treat this result with extra care." else t }
    private fun seenName(l: String): String = when (l) {
        "person" -> "a person"; "scene_object" -> "an object, a place or a document"; "unknown", "" -> "something I do not know"
        "other_animal" -> "another animal"; else -> "a " + l.replace('_', ' ')
    }
    private fun scoreLine(m: JSONObject): String = "Score %.3f, threshold %.3f (3%% miss target), mode %s, %d ms".format(Locale.US,
        m.optDouble("score"), m.optDouble("threshold"), m.optString("mode"), m.optLong("ms")) +
        (m.optString("model_decision").takeIf { it.isNotEmpty() }?.let { "; photo model alone said $it" } ?: "")
    private fun modeName(m: String) = when (m) { "single" -> "1 view (fast)"; "mv3_mean" -> "3 views, mean"; "mv3_max" -> "3 views, max"; else -> m }

    // ---------------------------------------------------------------- first start
    private fun showRole(): Unit = screen("Who are you?", if (role.isEmpty()) null else ::backToChat) {
        addView(text("Answers are written for you. You can change this later in the menu (≡).", 15f))
        btn("Farmer - simple steps") { role = "farmer"; backToChat() }
        btn("Vet - technical details") { role = "vet"; backToChat() }
        btn("Student - academic explanation") { role = "student"; backToChat() }
    }

    private fun newSession() = JSONObject().put("time", System.currentTimeMillis()).put("photo", "").put("role", role).put("decision", "none")
    private fun openLast() {
        val id = prefs.getLong("last_chat", 0L); val h = loadHistory()
        showChat((0 until h.length()).map { h.getJSONObject(it) }.firstOrNull { it.getLong("time") == id } ?: newSession())
    }
    private fun backToChat() = showChat(cur ?: newSession())
    private fun showBusy(msg: String): Unit = screen("Please wait", null) { addView(text(msg)) }

    // ---------------------------------------------------------------- chat AI choice
    private var chatModel: String
        get() = prefs.getString("chat_model", "") ?: ""
        set(v) { prefs.edit().putString("chat_model", v).apply() }
    private fun ggufs() = llmDir.listFiles { f -> f.name.endsWith(".gguf") }.orEmpty().sortedBy { it.name }
    /** The model used in chat: the one chosen in the menu, else a 0.8B file, else any; null = AI off or no file. */
    private fun chatModelFile(): File? {
        if (chatModel == "off") return null
        val all = ggufs()
        return all.firstOrNull { it.name == chatModel } ?: all.firstOrNull { "0.8B" in it.name } ?: all.firstOrNull()
    }
    private fun srcNote(c: Cards.Card) = "Source: ${c.source}" + if (c.vetChecked) "" else "\nDraft - not yet checked by a vet."

    // ---------------------------------------------------------------- the chat screen
    /** Messages, ready-question chips, input with 📎 (photo) and Send/Stop; ≡ opens the sidebar, + starts a new chat.
     *  Typed questions: meaning search + on-phone AI (streamed, checked by Grounding; failed check -> the fact card).
     *  Everything is saved in history.json (one entry per chat). */
    private fun showChat(r: JSONObject) {
        cur = r; drawerOpen = false; prefs.edit().putLong("last_chat", r.getLong("time")).apply()
        var d = r.getString("decision")
        val log = r.optJSONArray("chat") ?: JSONArray().also { r.put("chat", it) }
        val generating = AtomicBoolean(false)
        val stop = AtomicBoolean(false)
        var lastQ: String? = Sessions.messages(r).lastOrNull { it.optString("from") in setOf("user_typed", "user_tapped") }?.optString("text")
        val mf = chatModelFile()
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)

        val root = FrameLayout(this)
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setBackgroundColor(PAPER) }
        root.addView(col, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))

        // top bar: ≡  title / subtitle  +
        fun sub() = (if (d == "none") "No photo yet" else "Result: ${short(d)}") + "  ·  " + (mf?.let { "AI: ${it.nameWithoutExtension}" } ?: "AI off: fact cards")
        val bar = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; setBackgroundColor(Color.WHITE); setPadding(0, dp(4), 0, dp(4)) }
        val titleTv = text(Sessions.title(r, ::short), 17f, bold = true, color = BROWN).apply { setPadding(0, 0, 0, 0); maxLines = 1; ellipsize = TextUtils.TruncateAt.END }
        val subTv = text(sub(), 12f, color = GREY).apply { setPadding(0, 0, 0, 0); maxLines = 1; ellipsize = TextUtils.TruncateAt.END }
        val titleCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; addView(titleTv); addView(subTv) }
        fun refreshHead() { titleTv.text = Sessions.title(r, ::short); subTv.text = sub() }
        col.addView(bar)

        val sv = ScrollView(this); val msgs = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(12), dp(4), dp(12), dp(12)) }
        sv.addView(msgs)
        col.addView(sv, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        fun scroll() = sv.post { sv.fullScroll(View.FOCUS_DOWN) }

        fun place(b: LinearLayout, me: Boolean) {
            (b.layoutParams as LinearLayout.LayoutParams).apply { if (me) { leftMargin = dp(56); gravity = Gravity.END; width = LinearLayout.LayoutParams.WRAP_CONTENT } else rightMargin = dp(28) }
            if (!me) (b.background as GradientDrawable).setStroke(dp(1), Color.parseColor("#E0D6CC"))
            msgs.addView(b); scroll()
        }
        /** One text bubble; returns (text view, note view) so a streamed answer can be updated in place. */
        fun bubble(s: String, me: Boolean, note: String?): Pair<TextView, TextView> {
            val tv = text(s, 15.5f, color = if (me) Color.WHITE else INK).apply { setTextIsSelectable(!me) }     // long-press to copy
            val nv = text(note ?: "", 11.5f, color = if (me) Color.WHITE else GREY).apply { visibility = if (note.isNullOrEmpty()) View.GONE else View.VISIBLE }
            place(box(if (me) BROWN else Color.WHITE, tv, nv), me)
            return tv to nv
        }
        fun photoBubble(name: String) {
            val bm = thumb(File(histDir, name), dp(220)) ?: return
            val b = box(BROWN, ImageView(this).apply { setImageBitmap(bm); adjustViewBounds = true; maxHeight = dp(220); maxWidth = dp(220) })
            b.setPadding(dp(4), dp(4), dp(4), dp(4)); place(b, true)
        }
        fun resultBubble(m: JSONObject) {
            val dd = m.optString("decision"); val (t, c) = label(dd)
            val v = ArrayList<View>()
            if (m.has("box")) photoWithBox(m.optString("photo"), m.optJSONArray("box"), dp(240))?.let { bm ->
                v.add(ImageView(this).apply { setImageBitmap(bm); adjustViewBounds = true; maxHeight = dp(240) }) }
            v.add(box(c, text(t, 17f, bold = true, color = Color.WHITE)))
            v.add(text(resultText(m), 14.5f))
            if (role != "farmer" && m.has("score")) v.add(text(scoreLine(m), 12f, color = GREY))
            v.add(text("Screening only, not a diagnosis. A vet must confirm.", 12.5f, bold = true, color = GREY))
            place(box(Color.WHITE, *v.toTypedArray()), false)
        }
        /** Every message gets an id (m1, m2 ...) and "from": who wrote it (see from_means in shareChats). */
        fun record(s: String, me: Boolean, note: String?, from: String, extra: JSONObject? = null) {
            val m = JSONObject().put("id", "m${log.length() + 1}").put("from", from).put("me", me).put("time", System.currentTimeMillis())
                .put("text", s).put("note", note ?: "")
            extra?.keys()?.forEach { k -> m.put(k, extra.get(k)) }
            log.put(m); saveResult(r); refreshHead()
        }

        val chips = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; setPadding(dp(8), 0, dp(8), 0) }
        col.addView(HorizontalScrollView(this).apply { isHorizontalScrollBarEnabled = false; addView(chips) })
        val input = EditText(this).apply {
            hint = "Ask about FMD or lumpy skin disease"; inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
            imeOptions = EditorInfo.IME_ACTION_SEND; setTextColor(INK); textSize = 15.5f; setPadding(dp(14), dp(10), dp(14), dp(10))
            background = GradientDrawable().apply { setColor(Color.WHITE); setStroke(dp(1), BROWN); cornerRadius = dp(22).toFloat() }
        }
        val send = Button(this).apply { text = "Send"; isAllCaps = false; textSize = 15f; setTextColor(Color.WHITE)
            background = GradientDrawable().apply { setColor(BROWN); cornerRadius = dp(22).toFloat() } }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; setPadding(dp(4), dp(6), dp(10), dp(4)) }
        col.addView(row)
        col.addView(text("Screening only, not a diagnosis. Answers come from draft fact cards; a vet must confirm.", 11f, color = GREY).apply {
            gravity = Gravity.CENTER; setPadding(dp(8), 0, dp(8), dp(6)) })

        lateinit var setChips: (List<Cards.Card>) -> Unit
        /** Ready question: the fact card is shown at once (no model). */
        fun askCard(c: Cards.Card, q: String) {
            if (generating.get() || busy) return
            bubble(q, true, null); record(q, true, null, "user_tapped")
            val a = cards.answer(c, role); val n = srcNote(c)
            bubble(a, false, n); record(a, false, n, "card_ready_question", JSONObject().put("cards", JSONArray(listOf(c.id))))
            lastQ = q; setChips(cards.next(c))
        }
        setChips = { list -> chips.removeAllViews()
            list.ifEmpty { cards.start(d) }.forEach { c -> chips.addView(pill(c.title, false) { askCard(c, c.title) },
                LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { rightMargin = dp(6); topMargin = dp(4); bottomMargin = dp(2) }) } }

        /** Photo sent with 📎: checked here, then the chat talks about this result. */
        fun checkInChat(uri: Uri) {
            if (generating.get() || busy) return
            busy = true; generating.set(true)
            val (tv, _) = bubble("Checking the photo ...", false, null)
            thread {
                try {
                    val p = pipeline(); val m = mode.takeIf { it in p.pack.modes } ?: p.pack.appMode
                    val (a, bmp) = PhotoLoader.load(contentResolver, uri, p.maxSide)
                    val photo = "${System.currentTimeMillis()}.jpg"
                    File(histDir, photo).outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
                    val res = JSONObject().put("photo", photo)
                    if (minOf(a.w, a.h) < 64) res.put("decision", "retake").put("reason", "too_small")
                    else {
                        // species gate first (if its pack is loaded): person / object / unknown / other animal never reach the disease model
                        val g = gate()?.check(a)
                        val why = g?.let { Species.reason(it.route) }
                        if (g != null) res.put("species", g.label).put("gate_ms", g.ms)
                        if (why != null) res.put("decision", "retake").put("reason", why).put("seen", g!!.label)
                        else {
                            val c = p.run(a, listOf(m)).getValue(m)
                            val old = if (g == null) c.notCattle else null      // interim detector rule only when there is no gate pack
                            res.put("decision", if (old != null) "retake" else c.decision).put("score", c.score).put("threshold", c.threshold)
                                .put("mode", m).put("ms", c.ms)
                            c.box?.let { b -> res.put("box", JSONArray(b.toList())) }
                            old?.let { res.put("reason", "not_cattle").put("seen", it).put("model_decision", c.decision) }
                            g?.let { Species.warning(it.route) }?.let { res.put("warning", it) }
                        }
                    }
                    ui {
                        msgs.removeView(tv.parent as View)
                        Sessions.applyResult(r, res); d = r.getString("decision")
                        photoBubble(photo); record("", true, null, "user_photo", JSONObject().put("photo", photo))
                        resultBubble(res); record(label(d).first, false, resultText(res), "photo_model", res)
                        cards.start(d).firstOrNull()?.let { c ->
                            val a2 = cards.answer(c, role); val n = c.title + "\n" + srcNote(c)
                            bubble(a2, false, n); record(a2, false, n, "card_after_photo", JSONObject().put("cards", JSONArray(listOf(c.id))))
                            setChips(cards.next(c).ifEmpty { cards.start(d) })
                        } ?: setChips(emptyList())
                    }
                } catch (t: Throwable) {
                    ui { tv.text = "Could not check the photo: ${t.message ?: t}" }
                } finally { busy = false; generating.set(false) }
            }
        }
        onPhoto = { uri -> checkInChat(uri) }

        fun attach() {
            if (generating.get() || busy) return
            hideKeyboard(input)
            if (pack == null) {
                AlertDialog.Builder(this).setTitle("Model pack needed")
                    .setMessage("To check photos, load the model pack (phone_pack_v2.zip) once. Load gate_pack_v1.zip the same way to add the animal check.")
                    .setPositiveButton("Load model pack") { _, _ -> pickPack() }.setNegativeButton("Cancel", null).show()
                return
            }
            AlertDialog.Builder(this).setTitle("Add a cattle photo")
                .setItems(arrayOf("Take photo", "Choose from gallery")) { _, w -> if (w == 0) takePhoto() else pickPhoto() }.show()
        }

        /** Typed question. */
        fun typed() {
            if (generating.get()) { stop.set(true); return }                     // the Send button is "Stop" while writing
            if (busy) return
            val q = input.text.toString().trim(); if (q.isEmpty()) return
            input.setText(""); bubble(q, true, null); record(q, true, null, "user_typed")
            val (tv, nv) = bubble("...", false, "Looking in the fact cards ...")
            generating.set(true); stop.set(false); send.text = "Stop"
            val prev = lastQ; lastQ = q; val dq = d
            thread {
                var finalText = ""; var finalNote = ""; var next: List<Cards.Card> = emptyList(); var from = "error"
                val info = JSONObject()
                fun done(t: String, n: String, chipsAfter: List<Cards.Card>, src: String, used: List<Cards.Card>) {
                    finalText = t; finalNote = n; next = chipsAfter; from = src; info.put("cards", JSONArray(used.map { it.id }))
                }
                try {
                    val plan = if (minilmReady()) {
                        val tau = prefs.getFloat("tau", Chat.TAU.toFloat()).toDouble()
                        val s = sims(q)
                        info.put("search", "meaning").put("tau", tau)
                            .put("top_cos", JSONArray(s.entries.sortedByDescending { it.value }.take(3).map { "%s %.2f".format(Locale.US, it.key, it.value) }))
                        Chat.plan(cards, q, dq, s, tau, prev?.let { p -> { info.put("used_previous_question", p); sims("$p $q") } })
                    } else { info.put("search", "keyword (meaning-search model not downloaded)"); Chat.planKeyword(cards, q, dq) }
                    when {
                        plan is Chat.Plan.Direct -> done(cards.answer(plan.card, role), srcNote(plan.card), cards.next(plan.card),
                            if (cards.ruleCard(q) != null) "card_safety_rule" else "card_no_match", listOf(plan.card))
                        mf == null -> { val c = (plan as Chat.Plan.Model).facts[0]; done(cards.answer(c, role), "Closest fact card (AI is off).\n" + srcNote(c), cards.next(c), "card_ai_off", listOf(c)) }
                        else -> synchronized(Llm.lock) {
                            val facts = (plan as Chat.Plan.Model).facts
                            val threads = prefs.getInt("llm_threads", 4)
                            Llm.init(applicationInfo.nativeLibraryDir)
                            if (Llm.loaded != mf.path) {
                                ui { nv.text = "Loading the AI model (only the first time, about 10-30 s) ..." }
                                Llm.load(mf.path, Lab.CTX, threads).let { e -> if (e.isNotEmpty()) error(e) }
                            }
                            ui { nv.text = "Reading: " + facts.joinToString { it.title } }
                            val factsText = Grounding.factsText(facts, role)
                            var cut = false
                            val a = Llm.generate(Grounding.systemPrompt(role, dq), Grounding.userPrompt(facts, role, q), Chat.MAX_TOKENS, threads) { b ->
                                val t = Grounding.clean(String(b, Charsets.UTF_8))
                                if (Chat.stopNow(t, factsText, dq)) { cut = true; false }
                                else { ui { tv.text = t; nv.text = "Writing ... (checked when finished)"; scroll() }; !stop.get() }
                            }
                            val c = Grounding.check(a.text, factsText, q, dq)
                            info.put("model", mf.name).put("threads", threads).put("gen_tokens", a.genTokens).put("first_token_s", a.firstTokenMs / 1000)
                                .put("total_s", a.totalMs / 1000).put("flags", JSONArray(c.flags() + if (cut) listOf("stopped while writing") else emptyList()))
                                .put("stopped_by_user", stop.get())
                            if (cut || !c.ok) info.put("hidden_ai_text", Grounding.clean(a.text))
                            val speed = if (role == "farmer") "" else "\n%d tokens, %.1f s".format(a.genTokens, a.totalMs / 1000)
                            when {
                                cut || !c.ok -> done(cards.answer(facts[0], role),
                                    "The AI answer was hidden: it failed the safety check (${c.flags().ifEmpty { listOf("drug, dose or other disease") }.joinToString()}). Showing the fact card instead.\n" + srcNote(facts[0]), cards.next(facts[0]), "card_after_failed_ai_check", facts)
                                c.idk -> done(Grounding.IDK + " The fact cards do not answer this.", "Try one of these questions:", facts, "ai_idk", facts)
                                else -> done(Grounding.clean(a.text) + if (stop.get()) " ..." else "",
                                    "AI answer written only from: ${facts.joinToString { it.title }}. Auto-checked: no new numbers, drugs or other diseases." +
                                        (if (stop.get()) " Stopped by you." else "") + (if (facts.any { !it.vetChecked }) "\nDraft cards - not yet checked by a vet." else "") + speed,
                                    cards.next(facts[0]), "ai", facts)
                            }
                        }
                    }
                } catch (t: Throwable) {
                    done("Sorry, I could not answer (${t.message ?: t}). Tap a question below.", "", emptyList(), "error", emptyList())
                } finally {
                    ui {
                        tv.text = finalText; nv.text = finalNote; nv.visibility = if (finalNote.isEmpty()) View.GONE else View.VISIBLE
                        record(finalText, false, finalNote, from, info); setChips(next); send.text = "Send"; generating.set(false); scroll()
                    }
                }
            }
        }
        send.setOnClickListener { typed() }
        input.setOnEditorActionListener { _, _, _ -> if (!generating.get()) typed(); true }
        row.addView(iconBtn("📎") { attach() })
        row.addView(input, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(send, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { leftMargin = dp(8) })

        // sidebar (drawn over the chat)
        val scrim = View(this).apply { setBackgroundColor(Color.parseColor("#66000000")); visibility = View.GONE }
        root.addView(scrim, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        val dw = (resources.displayMetrics.widthPixels * 0.84).toInt()
        val drawer = ScrollView(this).apply { setBackgroundColor(Color.WHITE); translationX = -dw.toFloat(); elevation = dp(8).toFloat() }
        root.addView(drawer, FrameLayout.LayoutParams(dw, FrameLayout.LayoutParams.MATCH_PARENT))
        fun closeDrawer() { drawerOpen = false; scrim.visibility = View.GONE; drawer.animate().translationX(-dw.toFloat()).setDuration(180).start() }
        fun openDrawer() {
            if (generating.get() || busy) return
            hideKeyboard(input); drawer.removeAllViews(); drawer.addView(sidebar(r))
            drawerOpen = true; scrim.visibility = View.VISIBLE; drawer.animate().translationX(0f).setDuration(180).start()
        }
        scrim.setOnClickListener { closeDrawer() }
        bar.addView(iconBtn("≡") { openDrawer() })
        bar.addView(titleCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        bar.addView(iconBtn("+") { if (!generating.get() && !busy) showChat(newSession()) })

        onBack = { if (drawerOpen) closeDrawer() else { stop.set(true); finish() } }
        setContentView(root)

        if (Sessions.oldStylePhoto(r)) { photoBubble(r.getString("photo")); resultBubble(r) }   // chats from app 0.5
        if (log.length() == 0 && !Sessions.oldStylePhoto(r)) {
            val hi = "Hi! Send a cattle photo with 📎 and I will screen it for FMD and lumpy skin disease. You can also ask me about these " +
                "diseases: tap a ready question below or type your own." +
                (if (pack == null) "\n\nTo check photos, first load the model pack: menu ≡ → Load model pack." else "") +
                (if (mf != null) "\n\nThe AI answers only from the fact cards; if they do not cover it, I will say so." else "")
            bubble(hi, false, null)
        } else for (i in 0 until log.length()) log.getJSONObject(i).let { m ->
            when (m.optString("from")) {
                "user_photo" -> photoBubble(m.optString("photo"))
                "photo_model" -> resultBubble(m)
                else -> bubble(m.getString("text"), m.getBoolean("me"), m.optString("note"))
            }
        }
        setChips(emptyList())
    }

    /** Sidebar content: new chat, chat list (tap = open, long-press = rename / delete), settings, tools. */
    private fun sidebar(open: JSONObject): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(dp(16), dp(16), dp(16), dp(24))
        addView(text("SmartVet", 22f, bold = true, color = BROWN).apply { setPadding(0, 0, 0, 0) })
        addView(text("Offline FMD / LSD screening · ${myVersionName()}", 12f, color = GREY))
        btn("+  New chat", GREEN) { showChat(newSession()) }

        section(this, "Chats")
        val fmt = SimpleDateFormat("dd MMM, HH:mm", Locale.US)
        val list = Sessions.ordered(loadHistory())
        if (list.isEmpty()) addView(text("No chats yet.", 14f, color = GREY))
        for (s in list) {
            val isOpen = s.getLong("time") == open.getLong("time")
            val d = s.optString("decision", "none")
            val item = LinearLayout(this@MainActivity).apply {
                orientation = LinearLayout.VERTICAL; setPadding(dp(10), dp(6), dp(10), dp(6))
                background = GradientDrawable().apply { setColor(if (isOpen) SAND else Color.WHITE); cornerRadius = dp(8).toFloat() }
                addView(text(Sessions.title(s, ::short), 15f, bold = isOpen).apply { setPadding(0, 0, 0, 0); maxLines = 1; ellipsize = TextUtils.TruncateAt.END })
                addView(text(fmt.format(Date(Sessions.lastTime(s))) + "  ·  " + short(d), 12f, color = if (d == "none") GREY else label(d).second).apply { setPadding(0, 0, 0, 0) })
                setOnClickListener { if (!busy) showChat(s) }
                setOnLongClickListener { chatMenu(s); true }
            }
            addView(item, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(4) })
        }
        if (list.isNotEmpty()) addView(text("Long-press a chat to rename or delete it.", 11.5f, color = GREY))

        section(this, "Answers for")
        choice(listOf("farmer" to "Farmer", "vet" to "Vet", "student" to "Student"), role) { role = it; showChat(open) }

        section(this, "Chat AI")
        val g = ggufs()
        if (g.isEmpty()) addView(text("No AI model file yet: Model lab → Add model file. Without it, typed questions get the closest fact card.", 13f, color = GREY))
        else choice(listOf("off" to "Off (fact cards)") + g.map { it.name to it.nameWithoutExtension }, chatModelFile()?.name ?: "off") { chatModel = it; showChat(open) }

        section(this, "Photo check")
        val p = pack
        if (p == null) addView(text("Model pack not loaded.", 13f, color = GREY))
        else choice(p.modes.map { it to modeName(it) }, mode.ifEmpty { p.appMode }) { mode = it; showChat(open) }
        btn(if (p == null) "Load model pack" else "Reload model pack") { pickPack() }
        btn(if (gatePack == null) "Load animal check (gate_pack_v1.zip)" else "Reload animal check (${gatePack?.status})") { pickPack() }

        section(this, "Tools")
        btn("Check for update", GREEN) { checkUpdate() }
        btn("Share all chats (one file, every message with id and source)") { shareChats() }
        btn("Export all (zip with photos and chats)") { exportHistory() }
        if (p != null) btn("Self-test: 48 check photos", GREY) { selfTest() }
        btn("Model lab (tests)", GREY) { showLab() }
        addView(text("SmartVet screens for FMD and LSD only and can be wrong: in tests about 1.4% of sick photos were missed, about 10% on " +
            "a new photo source. Photos that are not cattle are caught only partly. Screening only, not a diagnosis. Answers come only " +
            "from fact cards; cards marked draft are not yet checked by a vet.", 12f, color = GREY).apply { setPadding(0, dp(14), 0, 0) })
    }

    private fun chatMenu(s: JSONObject) {
        AlertDialog.Builder(this).setTitle(Sessions.title(s, ::short)).setItems(arrayOf("Rename", "Delete")) { _, w ->
            if (w == 0) {
                val e = EditText(this).apply { setText(Sessions.title(s, ::short)); setSelectAllOnFocus(true) }
                AlertDialog.Builder(this).setTitle("Rename chat").setView(e)
                    .setPositiveButton("Save") { _, _ -> s.put("title", e.text.toString().trim()); saveResult(s); reopen(s) }
                    .setNegativeButton("Cancel", null).show()
            } else AlertDialog.Builder(this).setMessage("Delete this chat and its photos?")
                .setPositiveButton("Delete") { _, _ -> deleteChat(s) }.setNegativeButton("Cancel", null).show()
        }.show()
    }
    /** After a sidebar change: show the open chat again (the renamed one if it is the open one). */
    private fun reopen(changed: JSONObject) {
        val c = cur
        showChat(if (c == null || c.getLong("time") == changed.getLong("time")) changed else c)
    }
    private fun deleteChat(s: JSONObject) {
        val h = loadHistory(); val t = s.getLong("time")
        (0 until h.length()).firstOrNull { h.getJSONObject(it).getLong("time") == t }?.let { h.remove(it) }
        File(histDir, "history.json").writeText(h.toString())
        Sessions.photos(s).forEach { File(histDir, it).delete() }
        val c = cur
        showChat(if (c == null || c.getLong("time") == t) newSession() else c)
    }

    /** Writes this chat back into history.json (added at its first message). */
    private fun saveResult(r: JSONObject) {
        val h = loadHistory()
        val i = (0 until h.length()).firstOrNull { h.getJSONObject(it).getLong("time") == r.getLong("time") }
        if (i != null) h.put(i, r) else h.put(r)
        File(histDir, "history.json").writeText(h.toString())
    }
    private fun loadHistory(): JSONArray = File(histDir, "history.json").let { if (it.exists()) JSONArray(it.readText()) else JSONArray() }

    // ---------------------------------------------------------------- actions
    private fun pickPack(): Unit = startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }, 1)
    private fun takePhoto() {
        val uri = FileProvider.getUriForFile(this, "$packageName.files", camFile)
        val i = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply { putExtra(MediaStore.EXTRA_OUTPUT, uri); addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION or Intent.FLAG_GRANT_READ_URI_PERMISSION) }
        try { startActivityForResult(i, 2) } catch (e: Exception) { toast("No camera app found") }
    }
    private fun pickPhoto(): Unit = startActivityForResult(Intent(Intent.ACTION_GET_CONTENT).apply { type = "image/*" }, 3)
    private fun exportHistory(): Unit = startActivityForResult(Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
        addCategory(Intent.CATEGORY_OPENABLE); type = "application/zip"; putExtra(Intent.EXTRA_TITLE, "smartvet_history.zip") }, 4)

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        if ((requestCode == 2 || requestCode == 3) && onPhoto == null) backToChat()      // app was restarted while the camera was open
        when (requestCode) {
            1 -> data?.data?.let { loadPack(it) }
            2 -> onPhoto?.invoke(FileProvider.getUriForFile(this, "$packageName.files", camFile))
            3 -> data?.data?.let { u -> onPhoto?.invoke(u) }
            4 -> data?.data?.let { writeExport(it) }
            5 -> data?.data?.let { addModel(it) }
        }
    }

    private fun work(msg: String, f: () -> Unit) {
        busy = true; showBusy(msg); window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        thread {
            try { f() } catch (t: Throwable) { toast("Error: ${t.message ?: t}"); ui { backToChat() } }
            finally { busy = false; ui { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) } }
        }
    }

    private fun displayName(uri: Uri): String = contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { c -> if (c.moveToFirst()) c.getString(0) else null } ?: "file"

    /** Unpacks into pack_new first; the working pack is replaced only if the new one is valid (a wrong file keeps it). */
    private fun loadPack(uri: Uri): Unit = work("Loading the pack ...") {
        val name = displayName(uri)
        val head = contentResolver.openInputStream(uri)!!.use { val b = ByteArray(2); it.read(b); String(b, Charsets.US_ASCII) }
        require(head == "PK") { "'$name' is not a zip file. Choose phone_pack_v2.zip. Your current pack is kept." }
        val newDir = File(filesDir, "pack_new"); newDir.deleteRecursively(); newDir.mkdirs()
        try {
            val base = newDir.canonicalPath
            ZipInputStream(contentResolver.openInputStream(uri)).use { z ->
                var e: ZipEntry? = z.nextEntry
                while (e != null) {
                    val f = File(newDir, e.name).canonicalFile
                    require(f.path.startsWith(base)) { "bad path in zip" }
                    if (e.isDirectory) f.mkdirs() else { f.parentFile?.mkdirs(); f.outputStream().use { z.copyTo(it) } }
                    e = z.nextEntry
                }
            }
            if (GatePack.find(newDir) != null) {                 // gate_pack_v1.zip: the species gate, kept next to the disease pack
                synchronized(lock) { gateModel?.close(); gateModel = null }
                gateDir.deleteRecursively()
                require(newDir.renameTo(gateDir)) { "could not move the gate pack into place" }
                gatePack = GatePack.find(gateDir)
                toast("Animal check loaded (${gatePack?.method}, ${gatePack?.status})"); ui { backToChat() }
                return@work
            }
            Pack.find(newDir) ?: error("'$name' has no config.json or gate.json (not phone_pack_v2.zip / gate_pack_v1.zip, or download not finished). Your current pack is kept.")
        } catch (t: Throwable) { newDir.deleteRecursively(); throw t }
        synchronized(lock) { pipe?.close(); pipe = null }
        packDir.deleteRecursively()
        require(newDir.renameTo(packDir)) { "could not move the new pack into place" }
        pack = Pack.find(packDir)
        toast("Model pack loaded"); ui { backToChat() }
    }

    private fun pipeline(): Pipeline = synchronized(lock) { pipe ?: Pipeline(pack!!).also { pipe = it } }
    /** null when no gate pack is loaded (then the interim detector rule of 0.6 is used). */
    private fun gate(): SpeciesGate? = synchronized(lock) { gateModel ?: gatePack?.let { SpeciesGate(it).also { g -> gateModel = g } } }

    /** Gate pack check: its 22-24 check photos must get the notebook's label; the 48 cattle photos of the disease pack should pass; time. */
    private fun gateSelfTest(cattle: List<File>): JSONObject? {
        val g = gate() ?: return null; val gp = g.pack; val o = JSONObject().put("method", gp.method).put("status", gp.status)
        val ef = File(gp.root, "expected.json"); val ms = ArrayList<Long>(); val wrong = JSONArray()
        if (ef.exists()) {
            val exp = readJson(ef.readText()); val files = exp.getJSONArray("files"); var same = 0
            for (i in 0 until files.length()) {
                val r = g.check(limitSide(PhotoLoader.loadFile(File(gp.root, "check_images/" + files.getString(i))), 1024)); ms.add(r.ms)
                if (r.label == exp.getJSONArray("label").getString(i)) same++
                else wrong.put("${files.getString(i)}: notebook ${exp.getJSONArray("label").getString(i)}, phone ${r.label}")
            }
            o.put("same_label_as_notebook", "$same/${files.length()}")
        }
        var rej = 0
        for (f in cattle) { val r = g.check(PhotoLoader.loadFile(f)); ms.add(r.ms)
            if (Species.reason(r.route) != null) { rej++; if (wrong.length() < 20) wrong.put("${f.name}: cattle photo called ${r.label}") } }
        ms.sort()
        return o.put("cattle_check_photos_wrongly_rejected", "$rej/${cattle.size}").put("gate_ms_median", ms[ms.size / 2])
            .put("gate_ms_p90", ms[(ms.size * 9) / 10]).put("mismatches", wrong)
    }

    private fun writeExport(uri: Uri): Unit = work("Exporting ...") {
        ZipOutputStream(contentResolver.openOutputStream(uri)).use { z ->
            histDir.listFiles()!!.forEach { f -> z.putNextEntry(ZipEntry(f.name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
        }
        toast("Exported"); ui { backToChat() }
    }

    /** Same 48 check photos as notebook 07c-H: same box, score and decision as Python, per mode; plus time.
     *  Also counts how many of these (all cattle) the interim not-cattle check would wrongly reject. */
    private fun selfTest(): Unit = work("Self-test running (about 3-5 min) ...") {
        val p = pipeline(); val pk = p.pack
        val exp = readJson(File(pk.root, "expected.json").readText())
        val imgs = File(pk.root, "check_images").listFiles { f -> f.name.endsWith(".png") }!!.sortedBy { it.name }
        val same = HashMap<String, Int>(); val maxDiff = HashMap<String, Double>(); var sameBox = 0; var gate = 0
        val single = ArrayList<Long>(); val wrong = JSONArray()
        p.run(PhotoLoader.loadFile(imgs[0]), listOf(pk.appMode))                                     // warm-up
        for ((i, f) in imgs.withIndex()) {
            val a = PhotoLoader.loadFile(f)
            single.add(p.run(a, listOf("single")).getValue("single").ms)
            val res = p.run(a, pk.modes)
            res.values.first().notCattle?.let { gate++; wrong.put("$i ${f.name}: not-cattle check says '$it'") }
            val eb = exp.getJSONArray("box").opt(i)
            val b = res.values.first().box
            val okBox = if (eb == null || eb == JSONObject.NULL) b == null else b != null && (0 until 4).all { k -> kotlin.math.abs(b[k] - (eb as JSONArray).getInt(k)) <= 2 }
            if (okBox) sameBox++
            for ((m, r) in res) {
                val e = exp.getJSONObject(m)
                if (r.decision == e.getJSONArray("decision").getString(i)) same[m] = (same[m] ?: 0) + 1
                else if (wrong.length() < 20) wrong.put("$i $m: python ${e.getJSONArray("decision").getString(i)}, phone ${r.decision}")
                maxDiff[m] = maxOf(maxDiff[m] ?: 0.0, kotlin.math.abs(r.score - e.getJSONArray("score").getDouble(i)))
            }
            if (i % 8 == 0) ui { showBusy("Self-test: photo ${i + 1} / ${imgs.size}") }
        }
        val n = imgs.size; single.sort()
        val rep = JSONObject().put("app", myVersionName()).put("device", deviceInfo())
            .put("photos", n).put("same_box", "$sameBox/$n").put("single_view_ms_median", single[n / 2]).put("single_view_ms_p90", single[(n * 9) / 10])
            .put("peak_pss_MB", android.os.Debug.getPss() / 1024.0)
            .put("not_cattle_check_wrongly_rejected", "$gate/$n (all 48 are cattle photos: should be 0)").put("mismatches", wrong)
        for (m in pk.modes) rep.put(m, JSONObject().put("same_decision", "${same[m] ?: 0}/$n").put("max_score_diff", maxDiff[m] ?: 0.0)
            .put("pass_98pct", (same[m] ?: 0) >= 0.98 * n))
        ui { showBusy("Self-test: animal check ...") }
        rep.put("animal_check", runCatching { gateSelfTest(imgs) ?: "no gate pack loaded (interim detector rule in use)" }.getOrElse { "FAILED: ${it.message}" })
        lastReport = rep.toString(1)
        ui {
            screen("Self-test result", ::backToChat) {
                addView(text(lastReport, 13f))
                btn("Share report") { shareReport() }
            }
        }
    }

    // ---------------------------------------------------------------- update from GitHub (only the parts that changed)
    private val minilmDir by lazy { File(filesDir, "minilm") }
    private val MINILM_FILES = listOf("model_qint8_arm64.onnx", "vocab.txt")
    private fun minilmReady() = MINILM_FILES.all { File(minilmDir, it).length() > 0 }
    @Suppress("DEPRECATION")
    private fun myVersionCode(): Int = packageManager.getPackageInfo(packageName, 0).let { if (Build.VERSION.SDK_INT >= 28) it.longVersionCode.toInt() else it.versionCode }
    private fun myVersionName(): String = runCatching { packageManager.getPackageInfo(packageName, 0).versionName }.getOrNull() ?: "?"

    private fun checkUpdate(): Unit = work("Checking for updates (needs internet) ...") {
        val rem = Updater.parse(Updater.fetchText(Updater.BASE + "version.json"))
        val have = MINILM_FILES.associateWith { File(minilmDir, it).length() }.filterValues { it > 0 }
        val need = Updater.need(rem, myVersionCode(), cards.version, have)
        ui { showUpdate(rem, need) }
    }
    private fun showUpdate(rem: Updater.Remote, need: Updater.Need): Unit = screen("Update", ::backToChat) {
        addView(text("App: on the phone ${myVersionName()} (${myVersionCode()}), on GitHub ${rem.versionName} (${rem.versionCode})", 15f))
        addView(text("Fact cards: on the phone version ${cards.version}, on GitHub version ${rem.cardsVersion}", 15f))
        addView(text("Meaning-search model (MiniLM): " + if (minilmReady()) "on the phone" else "not downloaded yet (typed questions use keyword search)", 15f))
        if (need.nothing) addView(box(GREEN, text("Everything is up to date.", 16f, bold = true, color = Color.WHITE)))
        if (need.cards || need.minilm.isNotEmpty()) {
            val mb = (need.minilm.sumOf { rem.minilm.getValue(it) } + if (need.cards) rem.cardsBytes else 0L) / 1048576.0
            val what = listOfNotNull(if (need.cards) "fact cards" else null, if (need.minilm.isNotEmpty()) "meaning-search model" else null).joinToString(" + ")
            btn("Download $what (%.1f MB)".format(Locale.US, mb), GREEN) { downloadParts(rem, need) }
        }
        if (need.app) {
            btn("Download the new app (${rem.apkBytes / 1048576} MB) and install", GREEN) { downloadApp(rem) }
            addView(text("Your chats, model pack and AI model stay. Android asks once to allow installs from SmartVet.", 13f, color = GREY))
        }
        addView(text("Only the parts that changed are downloaded. Internet is used only on this screen.", 13f, color = GREY))
    }
    private fun downloadParts(rem: Updater.Remote, need: Updater.Need): Unit = work("Downloading ...") {
        if (need.cards) {
            val t = Updater.fetchText(Updater.BASE + "cards.json"); val c = Cards(t)
            require(c.version == rem.cardsVersion) { "cards.json version ${c.version}, expected ${rem.cardsVersion}" }
            File(filesDir, "cards.json").writeText(t)
            synchronized(lock) { cards = c; cardVec.clear() }
        }
        for (f in need.minilm) Updater.download(Updater.BASE + f, File(minilmDir, f), rem.minilm.getValue(f)) { n -> ui { showBusy("Downloading $f: ${n shr 20} MB ...") } }
        if (need.minilm.isNotEmpty()) synchronized(lock) { embedder?.close(); embedder = null; cardVec.clear() }
        toast("Updated"); ui { backToChat() }
    }
    @Suppress("DEPRECATION")
    private fun downloadApp(rem: Updater.Remote): Unit = work("Downloading the app ...") {
        val f = File(cacheDir, "update/SmartVet.apk")
        val ready = f.length() == rem.apkBytes && packageManager.getPackageArchiveInfo(f.path, 0)?.versionCode == rem.versionCode
        if (!ready) Updater.download(Updater.BASE + "SmartVet.apk", f, rem.apkBytes) { n -> ui { showBusy("Downloading the app: ${n shr 20} / ${rem.apkBytes shr 20} MB ...") } }
        ui { installApk(f) }
    }
    private fun installApk(f: File) {
        if (Build.VERSION.SDK_INT >= 26 && !packageManager.canRequestPackageInstalls()) {
            toast("Allow 'Install unknown apps' for SmartVet, then tap Check for update again (the download is kept).")
            startActivity(Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:$packageName"))); backToChat(); return
        }
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(uri, "application/vnd.android.package-archive")
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK))
        backToChat()
    }

    // ---------------------------------------------------------------- phase 2: model lab (tests only, not for farmers)
    private val llmDir by lazy { File(filesDir, "llm").apply { mkdirs() } }
    private val labDir by lazy { File(filesDir, "lab").apply { mkdirs() } }
    private var embedder: Embedder? = null
    private val cardVec = HashMap<String, FloatArray>()
    private val benchQs by lazy { Lab.questions(assets.open("bench_questions.json").bufferedReader().readText()) }
    private val MODEL_LINKS = listOf(
        "Qwen3 0.6B (382 MB): https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
        "Qwen3.5 0.8B (507 MB): https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf",
        "Gemma 3 1B (722 MB): https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_0.gguf")

    /** MiniLM is downloaded once (Check for update), not inside the APK; card vectors are rebuilt after a cards update. */
    private fun embedderReady(): Embedder = synchronized(lock) {
        require(minilmReady()) { "The meaning-search model is not downloaded yet: menu ≡ → Check for update (needs internet once, 23 MB)." }
        val e = embedder ?: Embedder(File(minilmDir, MINILM_FILES[0]).readBytes(), File(minilmDir, MINILM_FILES[1]).readLines()).also { embedder = it }
        if (cardVec.isEmpty()) for (c in cards.byId.values) if (c.keywords.isNotEmpty()) cardVec[c.id] = e.embed(cards.embedText(c))
        e
    }
    private fun sims(q: String): Map<String, Double> {
        val e = embedderReady(); val vecs = synchronized(lock) { HashMap(cardVec) }
        val v = e.embed(q); return vecs.mapValues { Embedder.cos(v, it.value) }
    }

    private fun showLab(): Unit = screen("Model lab", ::backToChat) {
        addView(text("Tests. Run each test, then tap Share report and send it.", 14f, color = GREY))
        addView(text("1. Meaning search", 17f, bold = true))
        if (!minilmReady()) addView(text("Needs the meaning-search model: menu ≡ → Check for update.", 14f, color = ORANGE))
        btn("Run meaning search test (${benchQs.size} questions, under 1 min)") { runRetrievalTest() }
        addView(text("2. Small language models", 17f, bold = true))
        addView(text("Download a .gguf file below in Chrome, then tap Add model file. Each test takes about 3-10 min; keep the app open.", 14f, color = GREY))
        for (f in ggufs()) {
            btn("Test ${f.name} (${f.length() / 1048576} MB)", GREEN) { runLlmTest(f) }
            btn("Delete ${f.name}", GREY) { f.delete(); showLab() }
        }
        btn("Add model file (.gguf)") {
            startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply { addCategory(Intent.CATEGORY_OPENABLE); type = "*/*" }, 5)
        }
        if (lastReport.isNotEmpty()) btn("Share last report") { shareReport() }
        addView(text("Files to download (free, no login):\n\n" + MODEL_LINKS.joinToString("\n\n"), 13f, color = GREY).apply {
            setLinkTextColor(BROWN); Linkify.addLinks(this, Linkify.WEB_URLS)
        })
    }

    private fun addModel(uri: Uri): Unit = work("Copying the model file ...") {
        val name = displayName(uri).let { if (it == "file") "model.gguf" else it }.replace(Regex("[^A-Za-z0-9._-]"), "_")
        require(name.endsWith(".gguf", ignoreCase = true)) { "not a .gguf file: $name" }
        val tmp = File(llmDir, "$name.part")
        contentResolver.openInputStream(uri)!!.use { inp ->
            tmp.outputStream().use { o ->
                val buf = ByteArray(1 shl 20); var done = 0L; var shown = 0L
                while (true) {
                    val n = inp.read(buf); if (n < 0) break
                    o.write(buf, 0, n); done += n
                    if (done - shown > (50L shl 20)) { shown = done; val mb = done shr 20; ui { showBusy("Copying $name: $mb MB ...") } }
                }
            }
        }
        val magic = tmp.inputStream().use { val b = ByteArray(4); it.read(b); String(b, Charsets.US_ASCII) }
        if (magic != "GGUF") { tmp.delete(); error("$name is not a GGUF model file (download not finished?)") }
        tmp.renameTo(File(llmDir, name))
        toast("Added $name"); ui { showLab() }
    }

    private fun runRetrievalTest(): Unit = work("Meaning search test ...") {
        val t0 = System.nanoTime(); embedderReady(); val loadS = (System.nanoTime() - t0) / 1e9
        val ms = ArrayList<Double>()
        val rep = Lab.retrievalReport(cards, benchQs) { q -> val t = System.nanoTime(); sims(q).also { ms.add((System.nanoTime() - t) / 1e6) } }
        ms.sort()
        rep.put("test", "meaning_search").put("app", myVersionName()).put("device", deviceInfo()).put("embedder_load_s", loadS).put("ms_per_question_median", ms[ms.size / 2])
        prefs.edit().putFloat("tau", rep.getDouble("best_tau").toFloat()).apply()                // chat uses the measured threshold
        showReport("Meaning search result", rep)
    }

    private fun runLlmTest(f: File): Unit = work("Starting ...") {
        Llm.init(applicationInfo.nativeLibraryDir)
        embedderReady()
        val rep = synchronized(Llm.lock) { Lab.llmReport(f, cards, benchQs, ::sims) { s -> ui { showBusy("${f.name}\n\n$s") } } }
        if (rep.has("threads_used")) prefs.edit().putInt("llm_threads", rep.getInt("threads_used")).apply()   // chat uses the fastest
        rep.put("test", "llm").put("app", myVersionName()).put("device", deviceInfo()).put("llama_system_info", Llm.systemInfo)
        showReport("Language model result", rep)
    }

    private fun deviceInfo(): String {
        val mi = android.app.ActivityManager.MemoryInfo()
        (getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(mi)
        return "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, RAM %.1f GB, %d cores".format(
            Locale.US, mi.totalMem / 1073741824.0, Runtime.getRuntime().availableProcessors())
    }
    private fun showReport(title: String, rep: JSONObject) {
        lastReport = rep.toString(1)
        File(labDir, "${rep.optString("test")}_${System.currentTimeMillis()}.json").writeText(lastReport)
        ui { screen(title, ::showLab) { addView(text(lastReport, 12f)); btn("Share report") { shareReport() } } }
    }

    /** One JSON file with every chat. Chat id = r<time>; every message id = r<time>-m<n> with "from" = who wrote it. */
    private fun shareChats() {
        val iso = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)
        val out = JSONObject().put("app", "SmartVet ${myVersionName()}").put("device", deviceInfo()).put("exported", iso.format(Date()))
            .put("role_now", role).put("chat_ai", chatModelFile()?.name ?: "off").put("cards_version", cards.version)
            .put("meaning_search", if (minilmReady()) "MiniLM" else "keyword (MiniLM not downloaded)")
            .put("tau", prefs.getFloat("tau", Chat.TAU.toFloat()).toDouble()).put("llm_threads", prefs.getInt("llm_threads", 4))
            .put("from_means", JSONObject()
                .put("user_photo", "photo sent by the user (file name = photo)")
                .put("photo_model", "result of the photo model for that photo (decision, score, threshold; reason not_cattle = interim check, model not used)")
                .put("card_after_photo", "first fact card shown after a photo result (no AI)")
                .put("user_typed", "question typed by the user").put("user_tapped", "ready question tapped by the user")
                .put("card_ready_question", "fact card shown for a tapped question (no AI)")
                .put("card_safety_rule", "danger or out-of-scope words -> fixed card (no AI)")
                .put("card_no_match", "no fact card close enough -> ask a vet (no AI)")
                .put("card_ai_off", "closest fact card, AI turned off")
                .put("ai", "written by the on-phone AI from the listed cards, passed the checks")
                .put("ai_idk", "AI said the cards do not answer this")
                .put("card_after_failed_ai_check", "AI answer failed a check and was hidden (hidden_ai_text); fact card shown")
                .put("error", "something failed"))
        val items = JSONArray()
        for (r in Sessions.ordered(loadHistory()).reversed()) {
            val rid = "r${r.getLong("time")}"; val d = r.getString("decision")
            val o = JSONObject().put("id", rid).put("title", Sessions.title(r, ::short)).put("time", iso.format(Date(r.getLong("time"))))
                .put("from", if (Sessions.oldStylePhoto(r)) "photo_model (app 0.5: one photo per chat)" else "chat").put("latest_decision", d)
            for (k in Sessions.RESULT_KEYS + "role") if (r.has(k) && k != "decision") o.put(k, r.get(k))
            val chat = r.optJSONArray("chat") ?: JSONArray(); val msgs = JSONArray()
            for (j in 0 until chat.length()) {
                val m = JSONObject(chat.getJSONObject(j).toString())
                m.put("id", "$rid-" + m.optString("id", "m${j + 1}"))
                if (!m.has("from")) m.put("from", if (m.optBoolean("me")) "user (older app version)" else "card (older app version)")
                msgs.put(m)
            }
            items.put(o.put("messages", msgs))
        }
        out.put("chats", items)
        val f = File(cacheDir, "share/smartvet_chats_${SimpleDateFormat("yyyyMMdd_HHmm", Locale.US).format(Date())}.json")
        f.parentFile?.mkdirs(); f.writeText(out.toString(1))
        val uri = FileProvider.getUriForFile(this, "$packageName.files", f)
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "application/json"; putExtra(Intent.EXTRA_STREAM, uri); putExtra(Intent.EXTRA_SUBJECT, f.name)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION) }, "Share all chats"))
    }
    private fun shareReport(): Unit = startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"; putExtra(Intent.EXTRA_TEXT, lastReport) }, "Share report"))
}

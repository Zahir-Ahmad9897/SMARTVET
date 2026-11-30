package org.smartvet.app

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.provider.MediaStore
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.os.Build
import android.provider.OpenableColumns
import android.text.util.Linkify
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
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
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream
import kotlin.concurrent.thread

/** SmartVet app, phase 1: photo check (07c-H phone pipeline) + guided conversation from fact cards. Offline. */
class MainActivity : Activity() {
    private val prefs by lazy { getSharedPreferences("smartvet", MODE_PRIVATE) }
    private val packDir by lazy { File(filesDir, "pack") }
    private val histDir by lazy { File(filesDir, "history").apply { mkdirs() } }
    private val camFile by lazy { File(cacheDir, "cam/photo.jpg").apply { parentFile?.mkdirs() } }
    private val cards by lazy { Cards(assets.open("cards.json").bufferedReader().readText()) }
    private var pack: Pack? = null
    private var pipe: Pipeline? = null
    private val lock = Any()
    @Volatile private var busy = false
    private var onBack: (() -> Unit)? = null
    private var lastReport = ""

    private var role: String
        get() = prefs.getString("role", "") ?: ""
        set(v) { prefs.edit().putString("role", v).apply() }
    private var mode: String
        get() = prefs.getString("mode", "") ?: ""
        set(v) { prefs.edit().putString("mode", v).apply() }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        pack = runCatching { Pack.find(packDir) }.getOrNull()
        if (role.isEmpty()) showRole() else showHome()
    }

    // ---------------------------------------------------------------- small UI helpers (no blue anywhere)
    private val INK = Color.parseColor("#212121"); private val BROWN = Color.parseColor("#5D4037")
    private val GREEN = Color.parseColor("#2E7D32"); private val RED = Color.parseColor("#C62828")
    private val ORANGE = Color.parseColor("#E65100"); private val GREY = Color.parseColor("#616161")
    private val PAPER = Color.parseColor("#FAF7F2")

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()
    private fun screen(title: String, back: (() -> Unit)?, build: LinearLayout.() -> Unit) {
        onBack = back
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
        text = label; isAllCaps = false; textSize = 17f; setTextColor(Color.WHITE)
        background = GradientDrawable().apply { setColor(color); cornerRadius = dp(10).toFloat() }
        setOnClickListener { if (!busy) f() }
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(8) }
    }.also { addView(it) }
    private fun LinearLayout.chip(label: String, f: () -> Unit) = Button(this@MainActivity).apply {
        text = label; isAllCaps = false; textSize = 15f; setTextColor(BROWN); gravity = Gravity.START or Gravity.CENTER_VERTICAL
        background = GradientDrawable().apply { setColor(Color.WHITE); setStroke(dp(1), BROWN); cornerRadius = dp(18).toFloat() }
        setOnClickListener { f() }
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(6) }
    }.also { addView(it) }
    private fun box(color: Int, vararg views: View) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL; setPadding(dp(14), dp(10), dp(14), dp(10))
        background = GradientDrawable().apply { setColor(color); cornerRadius = dp(12).toFloat() }
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply { topMargin = dp(10) }
        views.forEach { addView(it) }
    }
    private fun ui(f: () -> Unit) = runOnUiThread(f)
    private fun toast(s: String) = ui { android.widget.Toast.makeText(this, s, android.widget.Toast.LENGTH_LONG).show() }

    @Deprecated("Deprecated in Java")
    override fun onBackPressed() { val b = onBack; if (b != null && !busy) b() else if (!busy) super.onBackPressed() }

    // ---------------------------------------------------------------- screens
    private fun showRole(): Unit = screen("Who are you?", if (role.isEmpty()) null else ::showHome) {
        addView(text("Answers are written for you. You can change this later in Settings."))
        btn("Farmer - simple steps") { role = "farmer"; showHome() }
        btn("Vet - technical details") { role = "vet"; showHome() }
        btn("Student - academic explanation") { role = "student"; showHome() }
    }

    private fun showHome(): Unit = screen("SmartVet", null) {
        addView(text("Checks a cattle photo for FMD (foot-and-mouth disease) and LSD (lumpy skin disease). Works offline. " +
            "Answers for: ${role.replaceFirstChar { it.uppercase() }}", 15f, color = GREY))
        if (pack == null) {
            addView(box(Color.parseColor("#FFF3E0"), text("First load the model pack (phone_pack_v2.zip). You need to do this only once.", 15f)))
            btn("Load model pack") { pickPack() }
        } else {
            btn("Take photo", GREEN) { takePhoto() }
            btn("Choose from gallery", GREEN) { pickPhoto() }
        }
        addView(text("Good photo:", 16f, bold = true))
        addView(text("- the whole animal, OR close-up of mouth, feet, teats or skin lumps\n- daylight, phone held still\n- one animal in the middle", 15f))
        btn("History") { showHistory() }
        btn("Settings") { showSettings() }
    }

    private fun showBusy(msg: String): Unit = screen("Please wait", null) { addView(text(msg)) }

    private fun label(d: String): Pair<String, Int> = when (d) {
        "Healthy" -> "LOOKS HEALTHY" to GREEN
        "FMD" -> "POSSIBLE FMD (foot-and-mouth disease)" to RED
        "LSD" -> "POSSIBLE LUMPY SKIN DISEASE" to RED
        "refer" -> "REFER TO A VET" to ORANGE
        else -> "PLEASE TAKE A NEW PHOTO" to GREY
    }

    private fun showResult(r: JSONObject): Unit = screen("Result", ::showHome) {
        val d = r.getString("decision")
        val bmp = BitmapFactory.decodeFile(File(histDir, r.getString("photo")).path)
        if (bmp != null) {
            val m = bmp.copy(Bitmap.Config.ARGB_8888, true)
            r.optJSONArray("box")?.let { b ->
                val p = Paint().apply { style = Paint.Style.STROKE; strokeWidth = maxOf(3f, m.width / 150f); color = Color.parseColor("#FFC107") }
                Canvas(m).drawRect(b.getInt(0).toFloat(), b.getInt(1).toFloat(), b.getInt(2).toFloat(), b.getInt(3).toFloat(), p)
            }
            addView(ImageView(this@MainActivity).apply { setImageBitmap(m); adjustViewBounds = true; maxHeight = dp(320) })
        }
        val (t, c) = label(d)
        addView(box(c, text(t, 20f, bold = true, color = Color.WHITE)))
        addView(text(if (r.has("box")) "Animal found - checked the cropped area (yellow box)." else
            "No whole animal found - checked the whole photo (fine for close-ups of mouth, feet or skin).", 14f, color = GREY))
        cards.start(d).firstOrNull()?.let { first ->
            addView(text(first.title, 17f, bold = true))
            addView(text(cards.answer(first, role)))
            if (!first.vetChecked) addView(text("Draft answer - not yet checked by a vet.", 13f, color = ORANGE))
        }
        if (role != "farmer" && r.has("score")) addView(text("Score %.3f, threshold %.3f (3%% miss target), mode %s, %d ms".format(
            r.getDouble("score"), r.getDouble("threshold"), r.getString("mode"), r.getLong("ms")), 13f, color = GREY))
        addView(text("Screening only, not a diagnosis. A vet must confirm.", 14f, bold = true, color = GREY))
        btn("Ask questions about this result", GREEN) { showChat(r) }
        btn("Check another photo") { showHome() }
    }

    private fun showChat(r: JSONObject) {
        val d = r.getString("decision")
        lateinit var msgs: LinearLayout; lateinit var chips: LinearLayout; lateinit var sv: ScrollView
        fun bubble(s: String, me: Boolean, note: String? = null) {
            val tv = text(s, 15f, color = if (me) Color.WHITE else INK)
            val b = box(if (me) BROWN else Color.WHITE, tv)
            if (note != null) b.addView(text(note, 12f, color = if (me) Color.WHITE else GREY))
            (b.layoutParams as LinearLayout.LayoutParams).apply { if (me) leftMargin = dp(48) else rightMargin = dp(24) }
            msgs.addView(b); sv.post { sv.fullScroll(View.FOCUS_DOWN) }
        }
        fun setChips(list: List<Cards.Card>) { chips.removeAllViews(); (list.ifEmpty { cards.start(d) }).forEach { c -> chips.chip(c.title) { ask(c, c.title, ::bubble, ::setChipsFor) } } }
        setChipsFn = ::setChips
        onBack = { showResult(r) }
        val col = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(dp(12), dp(12), dp(12), dp(12)); setBackgroundColor(PAPER) }
        col.addView(text("Talk about: ${label(d).first}", 18f, bold = true, color = BROWN))
        sv = ScrollView(this); msgs = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }; sv.addView(msgs)
        col.addView(sv, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        chips = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        col.addView(ScrollView(this).apply { addView(chips) }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(190)))
        val input = EditText(this).apply { hint = "Type your question"; inputType = InputType.TYPE_CLASS_TEXT; imeOptions = EditorInfo.IME_ACTION_SEND; setTextColor(INK) }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        row.addView(input, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        val send = Button(this).apply { text = "Send"; isAllCaps = false; setTextColor(Color.WHITE); background = GradientDrawable().apply { setColor(BROWN); cornerRadius = dp(10).toFloat() } }
        row.addView(send); col.addView(row)
        fun typed() { val q = input.text.toString().trim(); if (q.isEmpty()) return; input.setText(""); ask(cards.search(q, d), q, ::bubble, ::setChipsFor) }
        send.setOnClickListener { typed() }
        input.setOnEditorActionListener { _, _, _ -> typed(); true }
        setContentView(col)
        bubble("Ask me about this result. Tap a question or type your own. I only answer from checked fact cards; if I don't know, I will say so.", false)
        setChips(emptyList())
    }
    private var setChipsFn: ((List<Cards.Card>) -> Unit)? = null
    private fun setChipsFor(c: Cards.Card) { setChipsFn?.invoke(cards.next(c)) }
    private fun ask(c: Cards.Card, q: String, bubble: (String, Boolean, String?) -> Unit, after: (Cards.Card) -> Unit) {
        bubble(q, true, null)
        val note = "Source: ${c.source}" + if (c.vetChecked) "" else "\nDraft - not yet checked by a vet."
        bubble(cards.answer(c, role), false, note)
        after(c)
    }

    private fun showHistory(): Unit = screen("History", ::showHome) {
        val h = loadHistory()
        if (h.length() == 0) addView(text("No checks yet."))
        val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US)
        for (i in h.length() - 1 downTo 0) {
            val r = h.getJSONObject(i)
            val (t, c) = label(r.getString("decision"))
            val row = LinearLayout(this@MainActivity).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; setPadding(0, dp(6), 0, dp(6)) }
            val opt = BitmapFactory.Options().apply { inSampleSize = 8 }
            BitmapFactory.decodeFile(File(histDir, r.getString("photo")).path, opt)?.let { row.addView(ImageView(this@MainActivity).apply { setImageBitmap(it) }, LinearLayout.LayoutParams(dp(64), dp(64))) }
            row.addView(text("  $t\n  ${fmt.format(Date(r.getLong("time")))}", 15f, bold = true, color = c))
            row.setOnClickListener { showResult(r) }
            addView(row)
        }
        if (h.length() > 0) btn("Export all (zip with photos and results)") { exportHistory() }
    }

    private fun showSettings(): Unit = screen("Settings", ::showHome) {
        addView(text("Answers written for: $role", 16f, bold = true))
        btn("Change: farmer / vet / student") { showRole() }
        val p = pack
        if (p != null) {
            val cur = mode.ifEmpty { p.appMode }
            addView(text("Check mode: $cur (recommended: ${p.appMode})", 16f, bold = true))
            for (m in p.modes) btn(when (m) { "single" -> "1 photo view (fast, recommended)"; "mv3_mean" -> "3 views, mean (slower)"; "mv3_max" -> "3 views, max (slowest, clears fewer healthy)"; else -> m },
                if (m == cur) GREEN else BROWN) { mode = m; showSettings() }
            btn("Self-test: 48 check photos (compare with Python)") { selfTest() }
        }
        btn(if (p == null) "Load model pack" else "Reload model pack") { pickPack() }
        btn("Model lab (phase 2 tests)", GREY) { showLab() }
        addView(text("About: SmartVet screens for FMD and LSD only. It can be wrong: in tests about 1.4% of sick photos were missed, " +
            "and about 10% on a new photo source. Screening only, not a diagnosis. Answers come only from fact cards; cards marked draft are not yet checked by a vet.", 13f, color = GREY))
    }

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
        when (requestCode) {
            1 -> data?.data?.let { loadPack(it) }
            2 -> check(FileProvider.getUriForFile(this, "$packageName.files", camFile))
            3 -> data?.data?.let { check(it) }
            4 -> data?.data?.let { writeExport(it) }
            5 -> data?.data?.let { addModel(it) }
        }
    }

    private fun work(msg: String, f: () -> Unit) {
        busy = true; showBusy(msg); window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        thread {
            try { f() } catch (t: Throwable) { toast("Error: ${t.message ?: t}"); ui { showHome() } }
            finally { busy = false; ui { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) } }
        }
    }

    private fun loadPack(uri: Uri): Unit = work("Loading the model pack (about 90 MB) ...") {
        synchronized(lock) { pipe?.close(); pipe = null }
        packDir.deleteRecursively(); packDir.mkdirs()
        val base = packDir.canonicalPath
        ZipInputStream(contentResolver.openInputStream(uri)).use { z ->
            var e: ZipEntry? = z.nextEntry
            while (e != null) {
                val f = File(packDir, e.name).canonicalFile
                require(f.path.startsWith(base)) { "bad path in zip" }
                if (e.isDirectory) f.mkdirs() else { f.parentFile?.mkdirs(); f.outputStream().use { z.copyTo(it) } }
                e = z.nextEntry
            }
        }
        pack = try { Pack.find(packDir) ?: error("no config.json in this zip - is it phone_pack_v2.zip?") } catch (t: Throwable) { packDir.deleteRecursively(); throw t }
        toast("Model pack loaded"); ui { showHome() }
    }

    private fun pipeline(): Pipeline = synchronized(lock) { pipe ?: Pipeline(pack!!).also { pipe = it } }

    private fun check(uri: Uri): Unit = work("Checking the photo ...") {
        val p = pipeline()
        val m = mode.takeIf { it in p.pack.modes } ?: p.pack.appMode
        val (a, bmp) = PhotoLoader.load(contentResolver, uri, p.maxSide)
        val id = System.currentTimeMillis()
        val photo = "$id.jpg"
        File(histDir, photo).outputStream().use { bmp.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        val r = JSONObject().put("time", id).put("photo", photo).put("role", role)
        if (minOf(a.w, a.h) < 64) r.put("decision", "retake")
        else {
            val res = p.run(a, listOf(m)).getValue(m)
            r.put("decision", res.decision).put("score", res.score).put("threshold", res.threshold).put("mode", m).put("ms", res.ms)
            res.box?.let { b -> r.put("box", JSONArray(b.toList())) }
        }
        val h = loadHistory().put(r); File(histDir, "history.json").writeText(h.toString())
        ui { showResult(r) }
    }

    private fun loadHistory(): JSONArray = File(histDir, "history.json").let { if (it.exists()) JSONArray(it.readText()) else JSONArray() }

    private fun writeExport(uri: Uri): Unit = work("Exporting ...") {
        ZipOutputStream(contentResolver.openOutputStream(uri)).use { z ->
            histDir.listFiles()!!.forEach { f -> z.putNextEntry(ZipEntry(f.name)); f.inputStream().use { it.copyTo(z) }; z.closeEntry() }
        }
        toast("Exported"); ui { showHistory() }
    }

    /** Same 48 check photos as notebook 07c-H: same box, score and decision as Python, per mode; plus time. */
    private fun selfTest(): Unit = work("Self-test running (about 3-5 min) ...") {
        val p = pipeline(); val pk = p.pack
        val exp = readJson(File(pk.root, "expected.json").readText())
        val imgs = File(pk.root, "check_images").listFiles { f -> f.name.endsWith(".png") }!!.sortedBy { it.name }
        val same = HashMap<String, Int>(); val maxDiff = HashMap<String, Double>(); var sameBox = 0
        val single = ArrayList<Long>(); val wrong = JSONArray()
        p.run(PhotoLoader.loadFile(imgs[0]), listOf(pk.appMode))                                     // warm-up
        for ((i, f) in imgs.withIndex()) {
            val a = PhotoLoader.loadFile(f)
            single.add(p.run(a, listOf("single")).getValue("single").ms)
            val res = p.run(a, pk.modes)
            val eb = exp.getJSONArray("box").opt(i)
            val b = res.values.first().box
            val okBox = if (eb == null || eb == JSONObject.NULL) b == null else b != null && (0 until 4).all { k -> kotlin.math.abs(b[k] - (eb as JSONArray).getInt(k)) <= 2 }
            if (okBox) sameBox++
            for ((m, r) in res) {
                val e = exp.getJSONObject(m)
                if (r.decision == e.getJSONArray("decision").getString(i)) same[m] = (same[m] ?: 0) + 1
                else if (wrong.length() < 10) wrong.put("$i $m: python ${e.getJSONArray("decision").getString(i)}, phone ${r.decision}")
                maxDiff[m] = maxOf(maxDiff[m] ?: 0.0, kotlin.math.abs(r.score - e.getJSONArray("score").getDouble(i)))
            }
            if (i % 8 == 0) ui { showBusy("Self-test: photo ${i + 1} / ${imgs.size}") }
        }
        val n = imgs.size; single.sort()
        val rep = JSONObject().put("device", "${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL}, Android ${android.os.Build.VERSION.RELEASE}")
            .put("photos", n).put("same_box", "$sameBox/$n").put("single_view_ms_median", single[n / 2]).put("single_view_ms_p90", single[(n * 9) / 10])
            .put("peak_pss_MB", android.os.Debug.getPss() / 1024.0).put("mismatches", wrong)
        for (m in pk.modes) rep.put(m, JSONObject().put("same_decision", "${same[m] ?: 0}/$n").put("max_score_diff", maxDiff[m] ?: 0.0)
            .put("pass_98pct", (same[m] ?: 0) >= 0.98 * n))
        lastReport = rep.toString(1)
        ui {
            screen("Self-test result", ::showSettings) {
                addView(text(lastReport, 13f))
                btn("Share report") { shareReport() }
            }
        }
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

    private fun embedderReady(): Embedder = synchronized(lock) {
        embedder ?: run {
            val model = assets.open("minilm/model_qint8_arm64.onnx").use { it.readBytes() }
            val vocab = assets.open("minilm/vocab.txt").bufferedReader().readLines()
            Embedder(model, vocab).also { e ->
                for (c in cards.byId.values) if (c.keywords.isNotEmpty()) cardVec[c.id] = e.embed(cards.embedText(c))
                embedder = e
            }
        }
    }
    private fun sims(q: String): Map<String, Double> { val v = embedderReady().embed(q); return cardVec.mapValues { Embedder.cos(v, it.value) } }

    private fun showLab(): Unit = screen("Model lab", ::showSettings) {
        addView(text("Phase 2 tests. Run each test, then tap Share report and send it.", 14f, color = GREY))
        addView(text("1. Meaning search", 17f, bold = true))
        btn("Run meaning search test (${benchQs.size} questions, under 1 min)") { runRetrievalTest() }
        addView(text("2. Small language models", 17f, bold = true))
        addView(text("Download a .gguf file below in Chrome, then tap Add model file. Each test takes about 3-10 min; keep the app open.", 14f, color = GREY))
        for (f in llmDir.listFiles { f -> f.name.endsWith(".gguf") }.orEmpty().sortedBy { it.name }) {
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
        val name = (contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { c -> if (c.moveToFirst()) c.getString(0) else null } ?: "model.gguf").replace(Regex("[^A-Za-z0-9._-]"), "_")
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
        rep.put("test", "meaning_search").put("device", deviceInfo()).put("embedder_load_s", loadS).put("ms_per_question_median", ms[ms.size / 2])
        showReport("Meaning search result", rep)
    }

    private fun runLlmTest(f: File): Unit = work("Starting ...") {
        Llm.init(applicationInfo.nativeLibraryDir)
        embedderReady()
        val rep = Lab.llmReport(f, cards, benchQs, ::sims) { s -> ui { showBusy("${f.name}\n\n$s") } }
        rep.put("test", "llm").put("device", deviceInfo()).put("llama_system_info", Llm.systemInfo)
        showReport("Language model result", rep)
    }

    private fun deviceInfo(): String {
        val mi = android.app.ActivityManager.MemoryInfo()
        (getSystemService(ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(mi)
        return "${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}, RAM %.1f GB, %d cores".format(
            mi.totalMem / 1073741824.0, Runtime.getRuntime().availableProcessors())
    }
    private fun showReport(title: String, rep: JSONObject) {
        lastReport = rep.toString(1)
        File(labDir, "${rep.optString("test")}_${System.currentTimeMillis()}.json").writeText(lastReport)
        ui { screen(title, ::showLab) { addView(text(lastReport, 12f)); btn("Share report") { shareReport() } } }
    }
    private fun shareReport(): Unit = startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
        type = "text/plain"; putExtra(Intent.EXTRA_TEXT, lastReport) }, "Share report"))
}

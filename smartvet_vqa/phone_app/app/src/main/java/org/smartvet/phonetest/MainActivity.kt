package org.smartvet.phonetest

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.util.zip.ZipInputStream
import kotlin.concurrent.thread
import kotlin.math.abs

/** Phone test: same 96 check photos as notebook 07c-F, same score and decision, measured on the device. */
class MainActivity : Activity() {
    private lateinit var out: TextView
    private lateinit var variantBox: Spinner
    private lateinit var runtimeBox: Spinner
    private val packDir by lazy { File(filesDir, "pack") }
    private val reports = JSONArray()
    @Volatile private var busy = false

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 24, 24, 24) }
        fun button(t: String, f: () -> Unit) = root.addView(Button(this).apply { text = t; setOnClickListener { f() } })
        fun spinner(items: List<String>) = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
        }.also { root.addView(it) }
        button("1. Load pack (phone_pack.zip)") { pickZip() }
        variantBox = spinner(listOf("fp32", "fp16", "int8"))
        runtimeBox = spinner(listOf("CPU", "CPU + XNNPACK"))
        button("2. Run test (selected)") { start(listOf(variantBox.selectedItem as String), listOf(runtimeBox.selectedItemPosition == 1)) }
        button("3. Run ALL (3 variants x 2 runtimes)") { start(listOf("fp32", "fp16", "int8"), listOf(false, true)) }
        button("4. Share report") { share() }
        out = TextView(this).apply { textSize = 12f; setTextIsSelectable(true) }
        root.addView(ScrollView(this).apply { addView(out) }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        setContentView(root)
        log(if (packRoot() != null) "Pack is loaded. Press 3 (Run ALL), then 4 (Share)." else "Step 1: load phone_pack.zip")
    }

    private fun log(s: String) = runOnUiThread { out.append(s + "\n") }

    private fun packRoot(): File? = packDir.walkTopDown().maxDepth(3).firstOrNull { it.name == "config.json" }?.parentFile

    private fun pickZip() {
        if (busy) return
        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE); type = "*/*"
        }, 1)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        val uri = data?.data ?: return
        if (resultCode != RESULT_OK) return
        busy = true
        thread {
            try {
                log("Unzipping ...")
                packDir.deleteRecursively(); packDir.mkdirs()
                val base = packDir.canonicalPath
                ZipInputStream(contentResolver.openInputStream(uri)).use { zis ->
                    var e = zis.nextEntry
                    while (e != null) {
                        val f = File(packDir, e.name).canonicalFile
                        require(f.path.startsWith(base)) { "bad path in zip" }
                        if (e.isDirectory) f.mkdirs() else { f.parentFile?.mkdirs(); f.outputStream().use { zis.copyTo(it) } }
                        e = zis.nextEntry
                    }
                }
                log(if (packRoot() != null) "Pack loaded. Press 3 (Run ALL), then 4 (Share)." else "ERROR: config.json not found in zip")
            } catch (t: Throwable) { log("ERROR loading pack: $t") } finally { busy = false }
        }
    }

    private fun start(variants: List<String>, xnn: List<Boolean>) {
        if (busy) return
        val root = packRoot() ?: run { log("Load the pack first."); return }
        busy = true
        thread {
            try { for (v in variants) for (x in xnn) runOne(root, v, x) }
            catch (t: Throwable) { log("ERROR: $t") } finally { busy = false; log("Done. Press 4 to share the report.") }
        }
    }

    private fun loadInput(file: File, size: Int, mean: FloatArray, std: FloatArray, buf: FloatBuffer) {
        val opt = BitmapFactory.Options().apply { inScaled = false; inPreferredConfig = Bitmap.Config.ARGB_8888; inPremultiplied = false }
        val bmp = BitmapFactory.decodeFile(file.path, opt)
        require(bmp.width == size && bmp.height == size) { "check photo must be ${size}x$size" }
        val px = IntArray(size * size); bmp.getPixels(px, 0, size, 0, 0, size, size); bmp.recycle()
        buf.clear()
        for (c in 0 until 3) {
            val shift = 16 - 8 * c
            for (p in px) buf.put(((p shr shift and 255) / 255f - mean[c]) / std[c])
        }
        buf.rewind()
    }

    private fun runOne(root: File, variant: String, xnn: Boolean) {
        val cfg = JSONObject(File(root, "config.json").readText())
        val exp = JSONObject(File(root, "expected.json").readText())
        val runtime = if (xnn) "CPU + XNNPACK" else "CPU"
        val files = cfg.getJSONObject("variants").optJSONObject(variant)
        if (files == null) { log("$variant: not in pack, skipped"); return }
        log("--- $variant | $runtime ---")
        val sc = Scoring(cfg)
        val size = cfg.getInt("input_px")
        val mean = cfg.getJSONArray("mean").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
        val std = cfg.getJSONArray("std").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
        val encs = files.keys().asSequence().toList()
        val env = OrtEnvironment.getEnvironment()
        val opts = OrtSession.SessionOptions()
        val report = JSONObject().put("variant", variant).put("runtime", runtime).put("device", device())
        try {
            if (xnn) { opts.setIntraOpNumThreads(1); opts.addXnnpack(mapOf("intra_op_num_threads" to "4")) } else opts.setIntraOpNumThreads(4)
            val t0 = SystemClock.elapsedRealtimeNanos()
            val sess = encs.associateWith { env.createSession(File(root, files.getString(it)).path, opts) }
            report.put("load_ms", (SystemClock.elapsedRealtimeNanos() - t0) / 1e6)
            report.put("model_files_MB", encs.sumOf { File(root, files.getString(it)).length() } / 1048576.0)
            val buf = FloatBuffer.allocate(3 * size * size)
            val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
            fun infer(): Pair<Map<String, Array<FloatArray>>, Map<String, FloatArray>> {
                val l = HashMap<String, Array<FloatArray>>(); val g = HashMap<String, FloatArray>()
                for ((n, s) in sess) {
                    buf.rewind()
                    OnnxTensor.createTensor(env, buf, shape).use { t ->
                        s.run(mapOf("image" to t)).use { r ->
                            @Suppress("UNCHECKED_CAST")
                            l[n] = (r.get(0).value as Array<Array<FloatArray>>)[0]
                            @Suppress("UNCHECKED_CAST")
                            g[n] = (r.get(1).value as Array<FloatArray>)[0]
                        }
                    }
                }
                return l to g
            }
            val imgs = File(root, "check_images").listFiles { f -> f.name.endsWith(".png") }!!.sortedBy { it.name }
            loadInput(imgs[0], size, mean, std, buf); repeat(3) { infer() }                 // warm-up
            val expDec = exp.getJSONArray("decision"); val expScore = exp.getJSONArray("score")
            val modelMs = ArrayList<Double>(); val totalMs = ArrayList<Double>()
            var same = 0; var maxDiff = 0.0; var peakPss = 0L
            val wrong = JSONArray()
            for ((i, f) in imgs.withIndex()) {
                val a = SystemClock.elapsedRealtimeNanos()
                loadInput(f, size, mean, std, buf)
                val b = SystemClock.elapsedRealtimeNanos()
                val (l, g) = infer()
                val (score, dec) = sc.decide(l, g)
                val c = SystemClock.elapsedRealtimeNanos()
                modelMs.add((c - b) / 1e6); totalMs.add((c - a) / 1e6)
                if (dec == expDec.getString(i)) same++ else if (wrong.length() < 10) wrong.put("$i: notebook ${expDec.getString(i)}, phone $dec")
                maxDiff = maxOf(maxDiff, abs(score - expScore.getDouble(i)))
                if (i % 8 == 0) { peakPss = maxOf(peakPss, Debug.getPss()); log("  photo ${i + 1}/${imgs.size}: ${"%.0f".format(modelMs.last())} ms") }
            }
            sess.values.forEach { it.close() }
            fun pct(x: List<Double>, q: Double) = x.sorted()[((x.size - 1) * q).toInt()]
            report.put("n_photos", imgs.size).put("same_decision", same.toDouble() / imgs.size).put("pass_98pct", same >= 0.98 * imgs.size)
                .put("max_score_diff", maxDiff).put("model_ms_median", pct(modelMs, 0.5)).put("model_ms_p90", pct(modelMs, 0.9))
                .put("total_ms_median", pct(totalMs, 0.5)).put("peak_pss_MB", peakPss / 1024.0).put("mismatches", wrong)
            log("$variant | $runtime: same decision ${same}/${imgs.size}, median ${"%.0f".format(pct(modelMs, 0.5))} ms, " +
                "load ${"%.0f".format(report.getDouble("load_ms"))} ms, peak memory ${"%.0f".format(peakPss / 1024.0)} MB")
        } catch (t: Throwable) {
            report.put("error", t.toString()); log("$variant | $runtime: ERROR $t")
        } finally { opts.close() }
        reports.put(report)
    }

    private fun device() = JSONObject().put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
        .put("android", Build.VERSION.RELEASE).put("sdk", Build.VERSION.SDK_INT).put("hardware", Build.HARDWARE)
        .put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else "unknown")
        .put("cores", Runtime.getRuntime().availableProcessors())

    private fun share() {
        if (reports.length() == 0) { log("Run a test first."); return }
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"; putExtra(Intent.EXTRA_TEXT, reports.toString(1))
        }, "Share report"))
    }
}

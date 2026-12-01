package org.smartvet.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.SystemClock
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer

/** phone_pack_v2 folder (config.json, ssdlite_fp32.onnx, 2 classifier onnx, check_images/, expected.json). */
class Pack(val root: File) {
    val cfg = readJson(File(root, "config.json").readText())
    init { require(cfg.has("detector") && cfg.has("modes")) { "this is not phone_pack_v2 (no detector/modes in config.json)" } }
    val modes: List<String> = cfg.getJSONObject("modes").keys().asSequence().toList()
    val appMode: String = cfg.optString("app_mode", "single")
    val operatingPoint: String = cfg.getDouble("operating_point").toString()
    fun threshold(mode: String) = cfg.getJSONObject("modes").getJSONObject(mode).getJSONObject("thresholds").getDouble(operatingPoint)
    fun combineRule(mode: String): String = cfg.getJSONObject("modes").getJSONObject(mode).getString("combine")
    fun nViews(mode: String) = cfg.getJSONObject("modes").getJSONObject(mode).getJSONArray("views").length()

    companion object {
        /** null if there is no config.json; otherwise Pack(...) and its real error message if it is not usable. */
        fun find(dir: File): Pack? = dir.walkTopDown().maxDepth(3).firstOrNull { it.name == "config.json" }?.parentFile?.let { Pack(it) }
    }
}

/** notCattle = name of a non-cattle object the detector is sure about (Gate), else null. The decision is unchanged by it
 *  (same as Python); the app turns it into "take a new photo". */
class CheckResult(val box: IntArray?, val score: Double, val decision: String, val threshold: Double, val mode: String, val ms: Long,
                  val notCattle: String? = null)

/** The phone pipeline of notebook 07c-H: SSDLite box -> views -> 2 classifiers -> score -> decision. No OCR. */
class Pipeline(val pack: Pack) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(1); addXnnpack(mapOf("intra_op_num_threads" to "4"))
    }
    private val cfg = pack.cfg
    val scoring = Scoring(cfg)
    private val phone = cfg.getJSONObject("phone")
    private val det = cfg.getJSONObject("detector")
    private val detSess = env.createSession(File(pack.root, det.getString("file")).path, opts)
    private val ids = det.getJSONArray("coco_label_ids").let { a -> (0 until a.length()).map { a.getLong(it) }.toSet() }
    private val cls = cfg.getJSONObject("classifier").let { o -> o.keys().asSequence().associateWith { env.createSession(File(pack.root, o.getString(it)).path, opts) } }
    private val px = cfg.getInt("input_px")
    private val mean = cfg.getJSONArray("mean").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
    private val std = cfg.getJSONArray("std").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
    val maxSide = phone.getInt("max_side")

    /** Detector once per photo: (animal box for the crop, non-cattle object name or null). */
    fun detect(a: Rgb): Pair<IntArray?, String?> {
        val dp = phone.getInt("det_px")
        OnnxTensor.createTensor(env, FloatBuffer.wrap(detInput(a, dp)), longArrayOf(1, 3, dp.toLong(), dp.toLong())).use { t ->
            detSess.run(mapOf("image" to t)).use { r ->
                @Suppress("UNCHECKED_CAST") val b = r.get(0).value as Array<FloatArray>
                val s = r.get(1).value as FloatArray
                val l = r.get(2).value as LongArray
                val minS = phone.getDouble("det_score")
                return phoneBox(b, s, l, ids, a.w, a.h, dp, minS) to Gate.notCattle(b, s, l, ids, dp, minS)
            }
        }
    }
    fun box(a: Rgb): IntArray? = detect(a).first

    private fun view(v: Rgb): Pair<Double, DoubleArray> {
        val x = classifierInput(v, px, mean, std)
        val lg = HashMap<String, Array<FloatArray>>(); val gt = HashMap<String, FloatArray>()
        for ((n, s) in cls) OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, px.toLong(), px.toLong())).use { t ->
            s.run(mapOf("image" to t)).use { r ->
                @Suppress("UNCHECKED_CAST")
                lg[n] = (r.get(0).value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST")
                gt[n] = (r.get(1).value as Array<FloatArray>)[0]
            }
        }
        return scoring.viewScore(lg, gt)
    }

    /** a = photo already limited to maxSide. Runs only the views the modes need; returns one result per mode. */
    fun run(a: Rgb, modes: List<String>): Map<String, CheckResult> {
        val t0 = SystemClock.elapsedRealtime()
        val (b, other) = detect(a)
        val need = modes.maxOf { pack.nViews(it) }
        val vs = phoneViews(a, b, phone.getDouble("zoom")).take(need).map { view(it) }
        val ms = SystemClock.elapsedRealtime() - t0
        return modes.associateWith { m ->
            val (s, l) = scoring.combine(vs.take(pack.nViews(m)), pack.combineRule(m))
            val lam = pack.threshold(m)
            CheckResult(b, s, scoring.decide(s, l, lam), lam, m, ms, other)
        }
    }

    override fun close() { detSess.close(); cls.values.forEach { it.close() }; opts.close() }
}

/** Photo file/uri -> upright RGB, long side <= maxSide. Big camera photos are first decoded at a reduced size
 *  (long side still >= 2 x maxSide), then resized exactly like Pillow. */
object PhotoLoader {
    fun load(cr: ContentResolver, uri: Uri, maxSide: Int): Pair<Rgb, Bitmap> {
        val bo = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        cr.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bo) }
        require(bo.outWidth > 0) { "not a readable photo" }
        var sample = 1
        while (maxOf(bo.outWidth, bo.outHeight) / (sample * 2) >= 2 * maxSide) sample *= 2
        val opt = BitmapFactory.Options().apply { inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888; inPremultiplied = false }
        var bmp = cr.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, opt) } ?: error("not a readable photo")
        val rot = runCatching { cr.openInputStream(uri)!!.use { ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1) } }.getOrDefault(1)
        val deg = when (rot) { ExifInterface.ORIENTATION_ROTATE_90 -> 90f; ExifInterface.ORIENTATION_ROTATE_180 -> 180f; ExifInterface.ORIENTATION_ROTATE_270 -> 270f; else -> 0f }
        if (deg != 0f) bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(deg) }, false)
        val a = limitSide(toRgb(bmp), maxSide)
        bmp.recycle()
        return a to toBitmap(a)
    }

    fun loadFile(f: File): Rgb {
        val opt = BitmapFactory.Options().apply { inScaled = false; inPreferredConfig = Bitmap.Config.ARGB_8888; inPremultiplied = false }
        val bmp = BitmapFactory.decodeFile(f.path, opt) ?: error("cannot read ${f.name}")
        return toRgb(bmp).also { bmp.recycle() }
    }

    fun toRgb(b: Bitmap): Rgb {
        val px = IntArray(b.width * b.height); b.getPixels(px, 0, b.width, 0, 0, b.width, b.height)
        for (i in px.indices) px[i] = px[i] and 0xFFFFFF
        return Rgb(b.width, b.height, px)
    }

    fun toBitmap(a: Rgb): Bitmap = Bitmap.createBitmap(IntArray(a.px.size) { a.px[it] or (0xFF shl 24) }, a.w, a.h, Bitmap.Config.ARGB_8888)
}

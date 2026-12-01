package org.smartvet.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.os.SystemClock
import java.io.File
import java.nio.FloatBuffer

/** Species gate decision (notebook 07i, same maths as smartvet/gate.py). Pure functions, tested without a phone.
 *  label = arg-max class if the photo is close enough to stored examples of that class (sims >= s_min), else "unknown".
 *  route = what the app does with that label (from gate.json, so a new species needs no code change). */
object Species {
    fun decide(logits: FloatArray, sims: FloatArray, classes: List<String>, sMin: Map<String, Double>): String {
        var k = 0
        for (i in logits.indices) if (logits[i] > logits[k]) k = i
        val name = classes[k]
        return if (sims[k] >= (sMin[name] ?: Double.POSITIVE_INFINITY)) name else "unknown"
    }

    fun route(label: String, routes: Map<String, String>): String = routes[label] ?: "reject_unknown"

    /** True when the photo goes to that disease pack, with or without a warning. */
    fun goesTo(route: String, pack: String = "cattle"): Boolean = route == "pack:$pack" || route.startsWith("pack:$pack:")

    /** "pack:cattle:warn_buffalo" -> "buffalo"; no warning -> null. */
    fun warning(route: String): String? = route.split(":").getOrNull(2)?.removePrefix("warn_")

    /** null = run the disease model; "not_supported" = a known animal without a disease pack; "not_animal" = person / object / unknown. */
    fun reason(route: String, pack: String = "cattle"): String? = when {
        goesTo(route, pack) -> null
        route == "not_supported" || route.startsWith("pack:") -> "not_supported"
        else -> "not_animal"
    }
}

class GateResult(val label: String, val route: String, val sim: Double, val ms: Long)

/** gate_pack_v1 folder: gate.json + the ONNX file (+ check_images/ and expected.json for the self-test). */
class GatePack(val root: File) {
    val cfg = readJson(File(root, "gate.json").readText())
    init { require(cfg.has("classes") && cfg.has("s_min") && cfg.has("route")) { "this is not a gate pack (gate.json has no classes / s_min / route)" } }
    val classes: List<String> = cfg.getJSONArray("classes").let { a -> (0 until a.length()).map { a.getString(it) } }
    val sMin: Map<String, Double> = cfg.getJSONObject("s_min").let { o -> o.keys().asSequence().associateWith { o.getDouble(it) } }
    val routes: Map<String, String> = cfg.getJSONObject("route").let { o -> o.keys().asSequence().associateWith { o.getString(it) } }
    val px: Int = cfg.getInt("input_px")
    val mean = cfg.getJSONArray("mean").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
    val std = cfg.getJSONArray("std").let { a -> FloatArray(3) { a.getDouble(it).toFloat() } }
    val model: File = root.listFiles { f -> f.name.endsWith(".onnx") }?.firstOrNull() ?: error("no .onnx file in the gate pack")
    val status: String = cfg.optString("status", "?")
    val method: String = cfg.optString("method", "?")

    companion object {
        fun find(dir: File): GatePack? = dir.walkTopDown().maxDepth(3).firstOrNull { it.name == "gate.json" }?.parentFile?.let { GatePack(it) }
    }
}

/** Runs before the disease model: which animal is this? Input = the same photo (long side <= 1024), resized like the notebook. */
class SpeciesGate(val pack: GatePack) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
    private val sess = env.createSession(pack.model.path, opts)

    fun check(a: Rgb): GateResult {
        val t0 = SystemClock.elapsedRealtime()
        val x = classifierInput(a, pack.px, pack.mean, pack.std)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, pack.px.toLong(), pack.px.toLong())).use { t ->
            sess.run(mapOf("image" to t)).use { r ->
                @Suppress("UNCHECKED_CAST") val logits = (r.get("logits").get().value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST") val sims = (r.get("sims").get().value as Array<FloatArray>)[0]
                val label = Species.decide(logits, sims, pack.classes, pack.sMin)
                return GateResult(label, Species.route(label, pack.routes), (sims.maxOrNull() ?: 0f).toDouble(), SystemClock.elapsedRealtime() - t0)
            }
        }
    }

    override fun close() { sess.close(); opts.close() }
}

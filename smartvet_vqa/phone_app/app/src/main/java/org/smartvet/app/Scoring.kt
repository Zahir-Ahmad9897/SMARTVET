package org.smartvet.app

import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/** Python json writes -Infinity / Infinity / NaN (e.g. "no threshold possible"); Android org.json refuses them.
 *  -Infinity -> -1e308 and Infinity -> 1e308 keep the same decisions; NaN -> null. */
fun readJson(text: String): JSONObject = JSONObject(text
    .replace(Regex("(?<=[:\\[,\\s])-Infinity(?=[\\s,\\]}])"), "-1e308")
    .replace(Regex("(?<=[:\\[,\\s])Infinity(?=[\\s,\\]}])"), "1e308")
    .replace(Regex("(?<=[:\\[,\\s])NaN(?=[\\s,\\]}])"), "null"))

/** Score and decision, same formulas as smartvet/eval/safety.py (logit_sick, decide) and notebook 07c-H. */
class Scoring(cfg: JSONObject) {
    val classes: List<String> = cfg.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
    val h = cfg.getInt("healthy_index")

    class Member(val encoder: String, val head: Int, val t: Double, val aMed: Double, val aS: Double, val bMed: Double, val bS: Double)

    val members: List<Member> = cfg.getJSONArray("members").let { a ->
        val idx = cfg.getJSONObject("member_output_index")
        List(a.length()) {
            val m = a.getJSONObject(it); val enc = m.getString("encoder")
            Member(enc, idx.getInt("${enc}_s${m.getInt("seed")}"), m.getDouble("T"), m.getDouble("a_med"),
                m.getDouble("a_s"), m.getDouble("b_med"), m.getDouble("b_s"))
        }
    }

    private fun logitSick(l: FloatArray, t: Double): Double {
        val z = DoubleArray(l.size) { l[it] / t }
        val dis = z.indices.filter { it != h }.map { z[it] }
        val m = dis.max()
        return m + ln(dis.sumOf { exp(it - m) }) - z[h]
    }

    /** One view. logits[encoder] = (heads x classes), gates[encoder] = (heads). Returns (score, mean logits / T). */
    fun viewScore(logits: Map<String, Array<FloatArray>>, gates: Map<String, FloatArray>): Pair<Double, DoubleArray> {
        var s = 0.0
        val lm = DoubleArray(classes.size)
        for (m in members) {
            val l = logits.getValue(m.encoder)[m.head]
            val a = (logitSick(l, m.t) - m.aMed) / m.aS
            val b = (gates.getValue(m.encoder)[m.head] - m.bMed) / m.bS
            s += max(a, b)
            for (c in classes.indices) lm[c] += l[c] / m.t
        }
        for (c in classes.indices) lm[c] /= members.size.toDouble()
        return s / members.size to lm
    }

    /** rule: "one" (first view), "mean", or "max" (score max, logits of that view). */
    fun combine(views: List<Pair<Double, DoubleArray>>, rule: String): Pair<Double, DoubleArray> = when (rule) {
        "one" -> views[0]
        "mean" -> views.sumOf { it.first } / views.size to DoubleArray(classes.size) { c -> views.sumOf { it.second[c] } / views.size }
        "max" -> views.maxBy { it.first }
        else -> error("unknown combine rule $rule")
    }

    /** Healthy if score <= threshold; else top disease, or "refer" if the averaged logits still say Healthy. */
    fun decide(score: Double, logits: DoubleArray, threshold: Double): String {
        if (score <= threshold) return classes[h]
        if (logits.indices.maxBy { logits[it] } == h) return "refer"
        return classes[logits.indices.filter { it != h }.maxBy { logits[it] }]
    }
}

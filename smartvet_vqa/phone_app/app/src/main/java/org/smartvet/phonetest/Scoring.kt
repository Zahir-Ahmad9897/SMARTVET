package org.smartvet.phonetest

import org.json.JSONObject
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/** Same score and decision as notebook 07c-D (smartvet/eval/safety.py: logit_sick, decide). */
class Scoring(cfg: JSONObject) {
    val classes: List<String> = cfg.getJSONArray("classes").let { a -> List(a.length()) { a.getString(it) } }
    private val h = cfg.getInt("healthy_index")
    val threshold: Double = cfg.getJSONObject("thresholds_per_source").getDouble(cfg.getDouble("operating_point").toString())

    class Member(val encoder: String, val head: Int, val t: Double, val aMed: Double, val aS: Double, val bMed: Double, val bS: Double)

    val members: List<Member> = cfg.getJSONArray("members").let { a ->
        val idx = cfg.getJSONObject("member_output_index")
        List(a.length()) {
            val m = a.getJSONObject(it)
            val enc = m.getString("encoder")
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

    /** logits[encoder] = (heads x 3), gates[encoder] = (heads). Returns (score, decision). */
    fun decide(logits: Map<String, Array<FloatArray>>, gates: Map<String, FloatArray>): Pair<Double, String> {
        var s = 0.0
        val lm = DoubleArray(classes.size)
        for (m in members) {
            val l = logits.getValue(m.encoder)[m.head]
            val a = (logitSick(l, m.t) - m.aMed) / m.aS
            val b = (gates.getValue(m.encoder)[m.head] - m.bMed) / m.bS
            s += max(a, b)
            for (c in classes.indices) lm[c] += l[c] / m.t
        }
        s /= members.size
        for (c in classes.indices) lm[c] /= members.size.toDouble()
        if (s <= threshold) return s to classes[h]
        val top = lm.indices.maxBy { lm[it] }
        if (top == h) return s to "refer"
        val topDisease = lm.indices.filter { it != h }.maxBy { lm[it] }
        return s to classes[topDisease]
    }
}

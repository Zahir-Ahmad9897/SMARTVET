package org.smartvet.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

class ScoringTest {
    private val cfg = JSONObject("""{"classes":["FMD","Healthy","LSD"],"healthy_index":1,
        "member_output_index":{"e_s1":0},
        "members":[{"encoder":"e","seed":1,"T":1.0,"a_med":0.0,"a_s":1.0,"b_med":0.0,"b_s":1.0}]}""")
    private val sc = Scoring(cfg)

    @Test fun readJsonAcceptsPythonInfinity() {
        // phone_pack_v2 config.json has "0.02": -Infinity (no threshold possible at 2%)
        val o = readJson("""{"thresholds": {"0.02": -Infinity, "0.03": 0.0993}, "a": [NaN, Infinity], "s": "-Infinity text"}""")
        assertEquals(-1e308, o.getJSONObject("thresholds").getDouble("0.02"), 0.0)
        assertEquals(0.0993, o.getJSONObject("thresholds").getDouble("0.03"), 0.0)
        assertEquals(1e308, o.getJSONArray("a").getDouble(1), 0.0)
        assertEquals("-Infinity text", o.getString("s"))
        assertEquals("FMD", sc.decide(0.0, doubleArrayOf(2.0, 0.0, 1.0), -1e308))       // nothing is cleared at -inf
    }

    @Test fun decideRules() {
        assertEquals("Healthy", sc.decide(0.5, doubleArrayOf(5.0, 0.0, 0.0), 0.5))      // score <= threshold
        assertEquals("refer", sc.decide(0.6, doubleArrayOf(0.0, 3.0, 1.0), 0.5))        // abnormal, logits say Healthy
        assertEquals("LSD", sc.decide(0.6, doubleArrayOf(1.0, 0.0, 2.0), 0.5))
        assertEquals("FMD", sc.decide(0.6, doubleArrayOf(2.0, 0.0, 1.0), 0.5))
    }

    @Test fun combineMaxTakesLogitsOfMaxView() {
        val v = listOf(1.0 to doubleArrayOf(1.0, 0.0, 0.0), 3.0 to doubleArrayOf(0.0, 0.0, 9.0))
        val (s, l) = sc.combine(v, "max")
        assertEquals(3.0, s, 0.0); assertEquals(9.0, l[2], 0.0)
        val (sm, lm) = sc.combine(v, "mean")
        assertEquals(2.0, sm, 0.0); assertEquals(4.5, lm[2], 0.0)
    }

    @Test fun viewScoreIsMaxOfTwoPaths() {
        // logit_sick = logsumexp(z_FMD, z_LSD) - z_Healthy = ln(e^0 + e^0) - 0 = ln 2 ; gate = 2 -> max = 2
        val (s, _) = sc.viewScore(mapOf("e" to arrayOf(floatArrayOf(0f, 0f, 0f))), mapOf("e" to floatArrayOf(2f)))
        assertEquals(2.0, s, 1e-9)
        val (s2, _) = sc.viewScore(mapOf("e" to arrayOf(floatArrayOf(0f, 0f, 0f))), mapOf("e" to floatArrayOf(-5f)))
        assertEquals(kotlin.math.ln(2.0), s2, 1e-9)
    }
}

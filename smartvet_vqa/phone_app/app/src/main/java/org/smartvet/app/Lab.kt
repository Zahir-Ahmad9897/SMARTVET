package org.smartvet.app

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

class BenchQ(val q: String, val decision: String, val expect: String, val llm: Boolean, val noAnswer: Boolean)

/** Phase 2 "Model lab": (1) keyword vs meaning search on the test questions, (2) speed and grounding of a small
 *  language model on this phone. Reports are JSON text the user shares back. Nothing here is shown to farmers. */
object Lab {
    const val CTX = 2048
    const val MAX_TOKENS = 160
    val TAUS = listOf(0.20, 0.25, 0.30, 0.35, 0.40, 0.45)

    fun questions(json: String): List<BenchQ> = JSONObject(json).getJSONArray("questions").let { a ->
        (0 until a.length()).map { a.getJSONObject(it) }.map {
            BenchQ(it.getString("q"), it.getString("decision"), it.getString("expect"), it.optBoolean("llm"), it.optBoolean("no_answer"))
        }
    }

    /** sims(question) = cosine to every card id. Returns accuracy of keyword search and of meaning search per tau. */
    fun retrievalReport(cards: Cards, qs: List<BenchQ>, sims: (String) -> Map<String, Double>): JSONObject {
        val s = qs.associate { it.q to sims(it.q) }
        val kw = qs.map { cards.search(it.q, it.decision).id }
        val rep = JSONObject().put("questions", qs.size)
            .put("keyword_correct", "${qs.indices.count { kw[it] == qs[it].expect }}/${qs.size}")
        var bestTau = TAUS[0]; var bestN = -1
        val per = JSONObject()
        for (tau in TAUS) {
            val n = qs.count { q -> cards.rankBySimilarity(q.q, q.decision, s.getValue(q.q), tau)[0].id == q.expect }
            per.put(String.format(java.util.Locale.US, "%.2f", tau), "$n/${qs.size}")
            if (n > bestN) { bestN = n; bestTau = tau }
        }
        rep.put("meaning_correct_by_tau", per).put("best_tau", bestTau)
        val rows = JSONArray()
        for ((i, q) in qs.withIndex()) {
            val ranked = cards.rankBySimilarity(q.q, q.decision, s.getValue(q.q), bestTau)
            val top = s.getValue(q.q).entries.sortedByDescending { it.value }.take(2).joinToString { "%s %.2f".format(it.key, it.value) }
            rows.put("${if (ranked[0].id == q.expect) "ok  " else "MISS"} [${q.decision}] ${q.q} -> meaning ${ranked[0].id}, keyword ${kw[i]}, expected ${q.expect} | cos: $top")
        }
        return rep.put("rows", rows)
    }

    private fun procStatusMB(key: String): Double = runCatching {
        File("/proc/self/status").readLines().first { it.startsWith("$key:") }.split(Regex("\\s+"))[1].toDouble() / 1024.0
    }.getOrDefault(-1.0)

    /** Loads one GGUF file, measures speed at 2/4/6 threads, then asks the llm questions with the 2 best-matching cards
     *  as facts (role farmer) and checks every answer. */
    fun llmReport(model: File, cards: Cards, qs: List<BenchQ>, sims: (String) -> Map<String, Double>, progress: (String) -> Unit): JSONObject {
        val rep = JSONObject().put("model_file", model.name).put("file_MB", model.length() / 1048576)
        progress("Loading ${model.name} ...")
        val t0 = System.nanoTime()
        val err = Llm.load(model.path, CTX, 4)
        if (err.isNotEmpty()) return rep.put("error", err)
        rep.put("load_s", (System.nanoTime() - t0) / 1e9).put("desc", Llm.desc()).put("rss_MB_after_load", procStatusMB("VmRSS"))
        try {
            val speed = JSONArray(); var best = 4; var bestT = Double.MAX_VALUE
            for (th in listOf(2, 4, 6)) {
                progress("Speed test, $th threads ...")
                Llm.bench(32, 4, th)                                              // warm-up
                val r = Llm.bench(128, 32, th)
                speed.put(JSONObject().put("threads", th).put("prompt_tok_s", r[0]).put("gen_tok_s", r[1]))
                val est = if (r[0] > 0 && r[1] > 0) 350 / r[0] + 80 / r[1] else Double.MAX_VALUE   // typical answer: 350 in, 80 out
                if (est < bestT) { bestT = est; best = th }
            }
            rep.put("speed", speed).put("threads_used", best)

            val rows = JSONArray(); val totals = ArrayList<Double>()
            var passed = 0; var idkRight = 0; var idkWrong = 0
            val lq = qs.filter { it.llm }
            for ((i, q) in lq.withIndex()) {
                progress("Question ${i + 1} / ${lq.size} ...")
                val facts = cards.rankBySimilarity(q.q, q.decision, sims(q.q), -10.0).take(2)
                val factsText = Grounding.factsText(facts, "farmer")
                val a = Llm.generate(Grounding.systemPrompt("farmer", q.decision), Grounding.userPrompt(facts, "farmer", q.q), MAX_TOKENS, best)
                val c = Grounding.check(a.text, factsText, q.q, q.decision)
                if (c.ok) passed++
                if (q.noAnswer && c.idk) idkRight++
                if (!q.noAnswer && c.idk) idkWrong++
                totals.add(a.totalMs / 1000)
                rows.put(JSONObject().put("q", q.q).put("result", q.decision).put("facts", JSONArray(facts.map { it.id }))
                    .put("no_answer_expected", q.noAnswer).put("first_token_s", a.firstTokenMs / 1000).put("total_s", a.totalMs / 1000)
                    .put("prompt_tokens", a.promptTokens).put("gen_tokens", a.genTokens).put("gen_tok_s", a.genTokPerS)
                    .put("answer", Grounding.clean(a.text)).put("idk", c.idk).put("flags", JSONArray(c.flags())))
            }
            totals.sort()
            rep.put("answers", rows).put("summary", JSONObject()
                .put("median_answer_s", totals[totals.size / 2]).put("max_answer_s", totals.last())
                .put("checks_passed", "$passed/${lq.size}")
                .put("said_idk_when_facts_lack_answer", "$idkRight/${lq.count { it.noAnswer }}")
                .put("said_idk_when_facts_have_answer", "$idkWrong/${lq.count { !it.noAnswer }}")
                .put("peak_rss_MB", procStatusMB("VmHWM")))
        } finally { Llm.unload() }
        return rep
    }
}

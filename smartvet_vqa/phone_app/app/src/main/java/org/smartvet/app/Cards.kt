package org.smartvet.app

import org.json.JSONObject

/** Fact cards (assets/cards.json) and the guided chat. Phase 1: answers come ONLY from cards, never generated. */
class Cards(json: String) {
    class Card(val id: String, val title: String, val keywords: List<String>, val text: Map<String, String>,
               val next: List<String>, val source: String, val vetChecked: Boolean)

    private val root = JSONObject(json)
    /** Fact-card set version: a downloaded cards.json is used only if its version is higher than the one in the APK. */
    val version: Int = root.optInt("version", 0)
    val byId: Map<String, Card> = root.getJSONArray("cards").let { a ->
        (0 until a.length()).map { a.getJSONObject(it) }.associate { o ->
            o.getString("id") to Card(o.getString("id"), o.getString("title"), o.getJSONArray("keywords").strings(),
                ROLES.associateWith { r -> o.getString(r) }, o.getJSONArray("next").strings(), o.getString("source"),
                o.getBoolean("vet_checked"))
        }
    }
    private val startIds: Map<String, List<String>> = root.getJSONObject("start").let { s -> s.keys().asSequence().associateWith { s.getJSONArray(it).strings() } }
    private val danger = root.getJSONArray("danger_words").strings()
    private val outOfScope = root.getJSONArray("out_of_scope_words").strings()
    val decisions: Set<String> get() = startIds.keys

    fun start(decision: String): List<Card> = startIds[decision].orEmpty().map { byId.getValue(it) }
    fun next(card: Card): List<Card> = card.next.map { byId.getValue(it) }
    fun answer(card: Card, role: String): String = card.text.getValue(role)

    private fun norm(question: String) = " " + question.lowercase().replace(Regex("[^a-z0-9' ]"), " ").replace(Regex("\\s+"), " ") + " "

    /** Safety rules first: danger words -> call_vet_now; out of scope -> ask_vet; else null. */
    fun ruleCard(question: String): Card? {
        val q = norm(question)
        if (danger.any { q.contains(" $it") }) return byId.getValue("call_vet_now")
        if (outOfScope.any { q.contains(" $it ") }) return byId.getValue("ask_vet")
        return null
    }

    /** +1 if the card is in this result's start list; +1 / -1 if the question names the card's own / the other disease. */
    private fun prior(c: Card, q: String, decision: String): Double {
        val fmd = Regex(" (fmd|foot|mouth) ").containsMatchIn(q); val lsd = Regex(" (lsd|lumpy|lump|lumps) ").containsMatchIn(q)
        var s = if (c.id in startIds[decision].orEmpty()) 0.25 else 0.0
        if (fmd && c.id.startsWith("fmd_")) s += 1.0
        if (lsd && c.id.startsWith("lsd_")) s += 1.0
        if ((fmd && c.id.startsWith("lsd_")) || (lsd && c.id.startsWith("fmd_"))) s -= 1.0
        return s
    }
    private val answerable get() = byId.values.filter { it.keywords.isNotEmpty() }

    /** Typed question -> one card by keyword hits. Rules first; no keyword hit -> ask_vet. */
    fun search(question: String, decision: String): Card {
        ruleCard(question)?.let { return it }
        val q = norm(question)
        var best: Card? = null; var bestScore = 0.0
        for (c in answerable) {
            val hits = c.keywords.count { q.contains(" $it ") }
            if (hits == 0) continue
            val s = hits + 2.0 * prior(c, q, decision)
            if (s > bestScore) { bestScore = s; best = c }
        }
        return if (best != null && bestScore >= 1.0) best else byId.getValue("ask_vet")
    }

    /** Text embedded for each card (meaning search). */
    fun embedText(c: Card): String = c.title + ". " + c.text.getValue("farmer")

    /** Typed question -> cards ranked by meaning. sims = cosine(question, card) per card id. Rules first;
     *  best score below tau -> [ask_vet]. Score = cosine + 0.1 x prior (result start list, disease named). */
    fun rankBySimilarity(question: String, decision: String, sims: Map<String, Double>, tau: Double): List<Card> {
        ruleCard(question)?.let { return listOf(it) }
        val q = norm(question)
        val ranked = answerable.map { it to (sims[it.id] ?: -1.0) + 0.1 * prior(it, q, decision) }.sortedByDescending { it.second }
        return if (ranked.isEmpty() || ranked[0].second < tau) listOf(byId.getValue("ask_vet")) else ranked.map { it.first }
    }

    companion object {
        val ROLES = listOf("farmer", "vet", "student")
        fun version(json: String): Int = JSONObject(json).optInt("version", 0)
        private fun org.json.JSONArray.strings() = (0 until length()).map { getString(it) }
    }
}

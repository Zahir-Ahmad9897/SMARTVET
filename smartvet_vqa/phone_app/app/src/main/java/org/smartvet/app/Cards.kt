package org.smartvet.app

import org.json.JSONObject

/** Fact cards (assets/cards.json) and the guided chat. Phase 1: answers come ONLY from cards, never generated. */
class Cards(json: String) {
    class Card(val id: String, val title: String, val keywords: List<String>, val text: Map<String, String>,
               val next: List<String>, val source: String, val vetChecked: Boolean)

    private val root = JSONObject(json)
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

    /** Typed question -> one card. Danger words -> call_vet_now; out of scope or no keyword hit -> ask_vet. */
    fun search(question: String, decision: String): Card {
        val q = " " + question.lowercase().replace(Regex("[^a-z0-9' ]"), " ").replace(Regex("\\s+"), " ") + " "
        if (danger.any { q.contains(" $it") }) return byId.getValue("call_vet_now")
        if (outOfScope.any { q.contains(" $it ") }) return byId.getValue("ask_vet")
        val fmd = Regex(" (fmd|foot|mouth) ").containsMatchIn(q); val lsd = Regex(" (lsd|lumpy|lump|lumps) ").containsMatchIn(q)
        val pref = startIds[decision].orEmpty()
        var best: Card? = null; var bestScore = 0.0
        for (c in byId.values) {
            if (c.keywords.isEmpty()) continue
            val hits = c.keywords.count { q.contains(" $it ") }
            if (hits == 0) continue
            var s = hits.toDouble()
            if (c.id in pref) s += 0.5
            if (fmd && c.id.startsWith("fmd_")) s += 2.0
            if (lsd && c.id.startsWith("lsd_")) s += 2.0
            if ((fmd && c.id.startsWith("lsd_")) || (lsd && c.id.startsWith("fmd_"))) s -= 2.0
            if (s > bestScore) { bestScore = s; best = c }
        }
        return if (best != null && bestScore >= 1.0) best else byId.getValue("ask_vet")
    }

    companion object {
        val ROLES = listOf("farmer", "vet", "student")
        private fun org.json.JSONArray.strings() = (0 until length()).map { getString(it) }
    }
}

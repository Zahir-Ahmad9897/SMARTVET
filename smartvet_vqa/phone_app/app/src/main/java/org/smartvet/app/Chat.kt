package org.smartvet.app

/** Phase 3: decides how a typed question is answered. The model never answers without fact cards. */
object Chat {
    const val TAU = 0.30          // default meaning-search threshold; Model lab saves the measured best one
    const val MAX_TOKENS = 200
    const val N_FACTS = 2

    sealed class Plan {
        /** Safety rule, out of scope, or no card close enough: show this card as it is (no model). */
        class Direct(val card: Cards.Card) : Plan()
        /** Model writes the answer from these cards; facts[0] is the fallback card. */
        class Model(val facts: List<Cards.Card>) : Plan()
    }

    /** sims = cosine of the question to each card. prevSims = same for "previous question + this one" (follow-ups
     *  like "how long?"); used only if the question alone is not close enough to any card. */
    fun plan(cards: Cards, q: String, decision: String, sims: Map<String, Double>, tau: Double,
             prevSims: (() -> Map<String, Double>)? = null): Plan {
        cards.ruleCard(q)?.let { return Plan.Direct(it) }
        var ranked = cards.rankBySimilarity(q, decision, sims, tau)
        if (ranked[0].id == "ask_vet" && prevSims != null) ranked = cards.rankBySimilarity(q, decision, prevSims(), tau)
        return if (ranked[0].id == "ask_vet") Plan.Direct(ranked[0]) else Plan.Model(ranked.take(N_FACTS))
    }

    /** Same plan without the meaning-search model (not downloaded yet): keyword search picks one card. */
    fun planKeyword(cards: Cards, q: String, decision: String): Plan {
        cards.ruleCard(q)?.let { return Plan.Direct(it) }
        val c = cards.search(q, decision)
        return if (c.id == "ask_vet") Plan.Direct(c) else Plan.Model(listOf(c))
    }

    /** Check while the answer is still being written: stop at once on a drug/dose word, another disease or a
     *  contradiction. Numbers are checked only at the end ("2." list markers arrive in pieces). Last word may be cut. */
    fun stopNow(partial: String, facts: String, decision: String): Boolean {
        val cut = partial.substring(0, partial.lastIndexOfAny(charArrayOf(' ', '\n', '.', ',')).coerceAtLeast(0))
        val c = Grounding.check(cut, facts, "", decision)
        return c.banned.isNotEmpty() || c.otherDiseases.isNotEmpty() || c.flipsResult
    }
}

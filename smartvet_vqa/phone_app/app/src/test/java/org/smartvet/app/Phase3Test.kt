package org.smartvet.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class Phase3Test {
    private val cards = Cards(File("src/main/assets/cards.json").readText())
    private fun sims(vararg hi: Pair<String, Double>) = cards.byId.keys.associateWith { 0.1 } + hi.toMap()

    @Test fun dangerWordsSkipTheModel() {
        val p = Chat.plan(cards, "my cow is lying down", "FMD", sims("fmd_spread" to 0.9), 0.3)
        assertTrue(p is Chat.Plan.Direct); assertEquals("call_vet_now", (p as Chat.Plan.Direct).card.id)
    }

    @Test fun noCloseCardGivesAskVetWithoutModel() {
        val p = Chat.plan(cards, "who won the match", "FMD", sims(), 0.3)
        assertEquals("ask_vet", (p as Chat.Plan.Direct).card.id)
    }

    @Test fun closeCardsGoToTheModelBestFirst() {
        val p = Chat.plan(cards, "how does it spread", "FMD", sims("fmd_spread" to 0.8, "fmd_now" to 0.5), 0.3)
        val f = (p as Chat.Plan.Model).facts
        assertEquals(listOf("fmd_spread", "fmd_now"), f.map { it.id })
    }

    @Test fun followUpUsesThePreviousQuestion() {
        var asked = false
        val p = Chat.plan(cards, "how long?", "FMD", sims(), 0.3) { asked = true; sims("fmd_spread" to 0.7) }
        assertTrue(asked); assertEquals("fmd_spread", (p as Chat.Plan.Model).facts[0].id)
        var asked2 = false   // not needed when the question alone matches
        Chat.plan(cards, "how does it spread", "FMD", sims("fmd_spread" to 0.8), 0.3) { asked2 = true; sims() }
        assertFalse(asked2)
    }

    private val facts = "[fmd_spread] How does FMD spread?\nThe virus can be in milk up to 4 days before the animal looks sick."

    @Test fun noPhotoChatHasStartQuestionsAndNeverJudgesTheAnimal() {
        assertTrue(cards.start("none").isNotEmpty())
        assertTrue(Grounding.systemPrompt("farmer", "none").contains("No photo was checked"))
        assertTrue(Grounding.check("Your cow has FMD.", facts, "q", "none").flipsResult)
        assertTrue(Grounding.check("Your cow is healthy.", facts, "q", "none").flipsResult)
        assertFalse(Grounding.check("If your cow has blisters, call a vet.", facts, "q", "none").flipsResult)
        assertTrue(Chat.plan(cards, "how does lumpy skin spread", "none", sims("lsd_spread" to 0.7), 0.3) is Chat.Plan.Model)
    }

    @Test fun streamingStopsOnDrugOrContradiction() {
        assertTrue(Chat.stopNow("You can give penicillin to", facts, "FMD"))
        assertTrue(Chat.stopNow("Your cow is healthy and ", facts, "FMD"))
        assertFalse(Chat.stopNow("Keep the cow apart.\n2", facts, "FMD"))      // a list number arriving is not a stop
        assertFalse(Chat.stopNow("Keep the cow apart from the do", facts, "FMD")) // cut word "do..." is not judged yet
    }
}

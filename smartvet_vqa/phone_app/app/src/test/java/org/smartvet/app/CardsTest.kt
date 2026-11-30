package org.smartvet.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class CardsTest {
    private val cards = Cards(File("src/main/assets/cards.json").readText())

    @Test fun graphIsComplete() {
        for (c in cards.byId.values) {
            for (n in c.next) assertTrue("${c.id} -> $n missing", n in cards.byId)
            for (r in Cards.ROLES) assertTrue("${c.id} has no $r text", c.text.getValue(r).isNotBlank())
            assertTrue("${c.id} has no source", c.source.isNotBlank())
        }
        for (d in listOf("Healthy", "FMD", "LSD", "refer", "retake")) assertTrue("no start chips for $d", cards.start(d).isNotEmpty())
    }

    @Test fun noDosesOrDrugAmounts() {
        val bad = Regex("\\b(mg|ml/kg|mg/kg|iu)\\b", RegexOption.IGNORE_CASE)
        for (c in cards.byId.values) for (t in c.text.values) assertTrue("${c.id}: dose-like text", !bad.containsMatchIn(t))
    }

    @Test fun dangerAndScope() {
        assertEquals("call_vet_now", cards.search("My cow is lying down and not eating", "FMD").id)
        assertEquals("call_vet_now", cards.search("many animals are sick in the village", "Healthy").id)
        assertEquals("ask_vet", cards.search("what is the price of milk", "Healthy").id)
        assertEquals("ask_vet", cards.search("what dose of medicine", "FMD").id)
        assertEquals("ask_vet", cards.search("tell me a joke", "FMD").id)
    }

    @Test fun searchFindsTheRightCard() {
        assertEquals("fmd_spread", cards.search("How does it spread?", "FMD").id)
        assertEquals("lsd_spread", cards.search("how do flies spread lumpy skin", "FMD").id)
        assertEquals("lsd_human", cards.search("Can my family drink milk?", "LSD").id)
        assertEquals("fmd_prevent", cards.search("is there a vaccine", "FMD").id)
    }
}

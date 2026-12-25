import Testing
@testable import RUAccentCoreML

@Suite struct RUAccent160Tests {

    @Test func analysisKeepsOriginalTextAndHidesUnsupportedChars() {
        let input = "Цена: 10%… \"Привет\" 😀"
        let sentence = AccentTextAnalysis.analyze(input)
        #expect(sentence.original == input)
        #expect(!sentence.modelText.contains("%"))
        #expect(!sentence.modelText.contains("…"))
        #expect(!sentence.modelText.contains("😀"))
        #expect(sentence.modelText.contains("\"Привет\""))
        #expect(sentence.tokens.contains { $0.text == "Привет" && $0.original == "Привет" })
    }

    @Test func caseNormalizedTextMatchesLowercaseCapsWords() {
        let sentence = AccentTextAnalysis.analyze("ВСЕ ЕЛКИ зеленые.")
        #expect(sentence.caseNormalizedText == "все елки зеленые.")
        #expect(sentence.caseNormalizedText.unicodeScalars.count
                == sentence.modelText.unicodeScalars.count)
    }

    @Test func joinForModel() {
        #expect(AccentTextAnalysis.joinForModel(["Привет", ",", "мир", "!"])
                == "Привет, мир!")
    }

    @Test func transferStressKeepsOriginalCase() {
        #expect(AccentTextAnalysis.transferStress("Замок", "зам+ок") == "Зам+ок")
        #expect(AccentTextAnalysis.transferStress("Тест", "тест") == "Тест")
        #expect(AccentTextAnalysis.transferStress("a", "abc") == "abc")
    }

    @Test func accentDecodeKeepsTheMostConfidentPrimaryStressOnly() {
        // "табы": 6 model rows = BOS + 4 letters + EOS. Two primary candidates: word
        // indexes 1 and 3 (model indexes 2 and 4). The higher-confidence one wins.
        var probs = [[Double]](repeating: [1, 0, 0], count: 6)
        probs[2] = [0.1, 0.8, 0.1]
        probs[4] = [0.1, 0.7, 0.2]
        let stressed = AccentRunner.putAccent(word: "табы", probs: probs)
        #expect(stressed == "т+абы")
        #expect(stressed.filter { $0 == "+" }.count == 1)
    }

    @Test func accentDecodeSkipsLongWords() {
        let word = String(repeating: "а", count: AccentRunner.maxWordLength + 1)
        #expect(AccentRunner.putAccent(word: word, probs: []) == word)
    }
}

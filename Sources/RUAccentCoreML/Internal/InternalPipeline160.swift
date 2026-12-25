import Foundation

/// RUAccent 1.6.0 sentence pipeline.
///
/// The old `processAllInternal` is kept for golden parity with the pre-1.6 port. This path follows
/// 1.6.0: visible-only model text with original spans, span-based M3/M4 lookup, case-preserving
/// `transfer_stress`, and reassembly against the untouched input sentence.
extension InternalPipeline {

    func processAllInternal160(_ text: String) throws -> String {
        var outputs: [String] = []
        for sentence in TextPipeline.splitBySentences(text) {
            outputs.append(try processSentence160(sentence))
        }
        return outputs.joined()
    }

    private func processSentence160(_ sentence: String) throws -> String {
        let sent = AccentTextAnalysis.analyze(sentence)
        var words: [Int: String] = [:]
        for (i, token) in sent.tokens.enumerated() where token.isWord && token.isClean {
            words[i] = token.text
        }
        guard !words.isEmpty else { return sentence }

        if configuration.restoreYo {
            words = try applyYo160(sent, to: words)
        }
        if configuration.useHomographModel {
            words = try applyOmographs160(sent, to: words)
        }
        words = try applyAccents160(sent, to: words)

        let chars = sent.original.scalarArray
        var out = String.UnicodeScalarView()
        var position = 0
        for i in words.keys.sorted() {
            let token = sent.tokens[i]
            guard token.origStart >= position, token.origEnd <= chars.count else { continue }
            out.append(contentsOf: chars[position..<token.origStart])
            out.append(contentsOf: words[i]!.unicodeScalars)
            position = token.origEnd
        }
        out.append(contentsOf: chars[position...])
        return String(out)
    }

    private func applyYo160(
        _ sent: AccentTextAnalysis.Sentence, to input: [Int: String]
    ) throws -> [Int: String] {
        var words = input
        let lower = sent.modelText.lowercased()
        var yoSpans: [LabelSpan] = []
        if lower.unicodeScalars.contains("е") {
            yoSpans = try yoGate.yoPredictionSpans(forSentence: lower)
        }
        for i in words.keys.sorted() {
            let token = sent.tokens[i]
            let lowerWord = token.text.lowercased()
            if let yoWord = dict.yoWord(lowerWord) {
                words[i] = TextPipeline.fixCapital(source: token.text, target: yoWord)
            }
            if !yoSpans.isEmpty,
               let yoHomograph = dict.yoHomograph(lowerWord),
               label(at: token.start, in: yoSpans, default: "NO_YO") == "YO" {
                words[i] = TextPipeline.fixCapital(source: token.text, target: yoHomograph)
            }
        }
        return words
    }

    private func applyOmographs160(
        _ sent: AccentTextAnalysis.Sentence, to input: [Int: String]
    ) throws -> [Int: String] {
        var words = input
        let context: [String] = sent.tokens.enumerated().map { i, token in
            if let word = words[i], AccentTextAnalysis.isAllCapsWord(token.text) {
                return word.lowercased()
            }
            return words[i] ?? token.text
        }

        struct Found {
            let index: Int
            let variants: [String]
        }
        var found: [Found] = []
        for i in words.keys.sorted() {
            if let variants = dict.omographVariants(words[i]!) {
                found.append(Found(index: i, variants: variants))
            }
        }
        guard !found.isEmpty else { return words }

        var markedTexts: [String] = []
        var hypotheses: [String] = []
        var numHypotheses: [Int] = []
        for item in found {
            var marked = context
            marked[item.index] = " <w>" + marked[item.index].lowercased() + "</w> "
            let text = AccentTextAnalysis.joinForModel(marked)
            markedTexts.append(contentsOf: Array(repeating: text, count: item.variants.count))
            hypotheses.append(contentsOf: item.variants)
            numHypotheses.append(item.variants.count)
        }

        let chosen = try omographGate.classify(
            markedTexts: markedTexts, hypotheses: hypotheses, numHypotheses: numHypotheses)
        for (idx, item) in found.enumerated() where idx < chosen.count {
            words[item.index] = AccentTextAnalysis.transferStress(words[item.index]!, chosen[idx])
        }
        return words
    }

    private func applyAccents160(
        _ sent: AccentTextAnalysis.Sentence, to input: [Int: String]
    ) throws -> [Int: String] {
        var words = input
        let usageSpans = try stressGate.stressUsageSpans(forSentence: sent.caseNormalizedText)
        for i in words.keys.sorted() {
            let word = words[i]!
            if word.unicodeScalars.contains("+") { continue }
            if !usageSpans.isEmpty,
               label(at: sent.tokens[i].start, in: usageSpans, default: "STRESS") != "STRESS" {
                continue
            }
            let lowerWord = word.lowercased()
            if let stressed = dict.accent(lowerWord) {
                words[i] = AccentTextAnalysis.transferStress(word, stressed)
            } else if TextPipeline.countVowels(word) > 1, configuration.useNeuralAccentor {
                words[i] = try accentGate.putAccent(word)
            }
        }
        return words
    }

    private func label(at position: Int, in spans: [LabelSpan], default defaultValue: String) -> String {
        for span in spans where span.start <= position && position < span.end {
            return span.label
        }
        return defaultValue
    }
}

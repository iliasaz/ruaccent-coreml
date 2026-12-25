import Foundation

/// Port of RUAccent 1.6.0 `TextPreprocessor.analyze` / `join_for_model` and the two small
/// `text_postprocessor` helpers.
///
/// The pre-1.6 pipeline normalized the whole sentence (dropping `%`, `…`, quotes, emoji and more)
/// and indexed model labels positionally against word tokens. 1.6.0 hides chars the models do not
/// know while keeping their original spans, then applies the chosen words back into the untouched
/// sentence. That is what preserves the text and fixes stress shifts after punctuation.
enum AccentTextAnalysis {

    struct Token {
        /// Token as the models see it (`" - "` is exposed as `" ~ "`).
        let text: String
        /// Scalar span in the filtered model text.
        let start: Int
        let end: Int
        /// Scalar span in the original sentence.
        let origStart: Int
        let origEnd: Int
        let original: String

        var isWord: Bool {
            guard let first = text.unicodeScalars.first else { return false }
            return ScalarPredicates.isWord(first)
        }

        var isClean: Bool { original == text }
    }

    struct Sentence {
        let original: String
        /// Sentence with only `MODEL_CHARS`; offsets match `tokens`.
        let modelText: String
        let tokens: [Token]

        /// Model text with ALL-CAPS words lowercased without changing offsets.
        var caseNormalizedText: String {
            let chars = modelText.scalarArray
            var out = chars
            for token in tokens where AccentTextAnalysis.isAllCapsWord(token.text) {
                let lower = token.text.lowercased().scalarArray
                guard lower.count == token.end - token.start else { continue }
                out.replaceSubrange(token.start..<token.end, with: lower)
            }
            return out.asString
        }
    }

    /// Characters kept for the neural models — exactly upstream 1.6.0 `MODEL_CHARS`.
    static func isModelScalar(_ scalar: Unicode.Scalar) -> Bool {
        let value = scalar.value
        if (0x61...0x7A).contains(value) || (0x41...0x5A).contains(value)
            || (0x30...0x39).contains(value) { return true }
        if (0x0430...0x044F).contains(value) || (0x0410...0x042F).contains(value) { return true }
        if value == 0x0451 || value == 0x0401 { return true }
        if ScalarPredicates.isSpace(scalar) { return true }
        switch scalar {
        case "—", ".", ",", "!", "?", ":", ";", "\"", "'", "(", ")", "{", "}", "[", "]",
             "«", "»", "„", "“", "”", "-":
            return true
        default:
            return false
        }
    }

    static func analyze(_ sentence: String) -> Sentence {
        let original = sentence.scalarArray
        var keep: [Int] = []
        var modelScalars: [Unicode.Scalar] = []
        for (index, scalar) in original.enumerated() where isModelScalar(scalar) {
            keep.append(index)
            modelScalars.append(scalar)
        }
        let modelText = modelScalars.asString
        let swapped = modelText.replacingOccurrences(of: " - ", with: " ~ ").scalarArray

        var tokens: [Token] = []
        func appendToken(start: Int, end: Int) {
            guard start < end, keep.indices.contains(start),
                  keep.indices.contains(end - 1) else { return }
            let first = keep[start]
            let last = keep[end - 1]
            let origEnd = last + 1
            tokens.append(Token(
                text: Array(swapped[start..<end]).asString,
                start: start,
                end: end,
                origStart: first,
                origEnd: origEnd,
                original: Array(original[first..<origEnd]).asString
            ))
        }

        var i = 0
        while i < swapped.count {
            let scalar = swapped[i]
            if ScalarPredicates.isWord(scalar) {
                let start = i
                i += 1
                while i < swapped.count, ScalarPredicates.isWord(swapped[i]) { i += 1 }
                appendToken(start: start, end: i)
            } else if !ScalarPredicates.isSpace(scalar) {
                let start = i
                i += 1
                while i < swapped.count,
                      !ScalarPredicates.isWord(swapped[i]),
                      !ScalarPredicates.isSpace(swapped[i]) { i += 1 }
                appendToken(start: start, end: i)
            } else {
                i += 1
            }
        }

        return Sentence(original: sentence, modelText: modelText, tokens: tokens)
    }

    /// `TextPreprocessor.join_for_model`: join with single spaces, then glue spaces before
    /// punctuation (and around hyphens), as the homograph model saw during training.
    static func joinForModel(_ words: [String]) -> String {
        var text = words.joined(separator: " ")
        for scalar in "!\"#$%&'()*,./:;<=>?@[\\]^_`{|}-".unicodeScalars {
            let char = String(scalar)
            if scalar == "-" {
                text = text.replacingOccurrences(of: " -", with: "-")
                text = text.replacingOccurrences(of: "- ", with: "-")
            }
            text = text.replacingOccurrences(of: " " + char, with: char)
        }
        return text.replacingOccurrences(of: "~", with: "-")
    }

    static func isAllCapsWord(_ text: String) -> Bool {
        let scalars = text.unicodeScalars
        guard scalars.count >= 2 else { return false }
        return scalars.allSatisfy { scalar in
            let value = scalar.value
            return (0x41...0x5A).contains(value)
                || (0x0410...0x042F).contains(value)
                || value == 0x0401 // Ё
        }
    }

    /// `text_postprocessor.transfer_stress`: move the `+` marks of `stressed` onto `word`
    /// (keeping the original letters/casing). If the letter counts differ, return `stressed`.
    static func transferStress(_ word: String, _ stressed: String) -> String {
        let withoutPlus = stressed.replacingOccurrences(of: "+", with: "")
        let wordScalars = word.scalarArray
        let plain = withoutPlus.scalarArray
        guard plain.count == wordScalars.count else { return stressed }
        var out = String.UnicodeScalarView()
        var wordIndex = 0
        for scalar in stressed.unicodeScalars {
            if scalar == "+" {
                out.append(scalar)
            } else {
                out.append(wordScalars[wordIndex])
                wordIndex += 1
            }
        }
        return String(out)
    }
}

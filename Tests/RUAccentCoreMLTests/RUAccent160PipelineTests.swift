import Testing
@testable import RUAccentCoreML

/// End-to-end coverage of the 1.6.0 public path. Skipped when the local model artifacts are absent,
/// like the other integration suites in this package.
@Suite struct RUAccent160PipelineTests {

    private static func makeRUAccent() -> RUAccent? {
        guard let pipeline = InternalPipelineTests.pipeline else { return nil }
        return RUAccent(pipeline: pipeline, configuration: .init())
    }

    @Test func oneStressPerWord() throws {
        try #require(InternalPipelineTests.artifactsPresent, "artifacts missing — skipping")
        let accentor = try #require(Self.makeRUAccent())
        let out = try accentor.stress(
            "Табы между словами Байденом и Зеленским.", notation: .plusBeforeVowel)
        #expect(out == "Т+абы м+ежду слов+ами Б+айденом и Зел+енским.")
    }

    @Test func quotesAndEllipsisSurvive() throws {
        try #require(InternalPipelineTests.artifactsPresent, "artifacts missing — skipping")
        let accentor = try #require(Self.makeRUAccent())
        let out = try accentor.stress(
            "Он сказал: \"Привет\" - и ушёл. Я  пойду – сказал он.", notation: .plusBeforeVowel)
        #expect(out.contains("\"Прив+ет\""))
        #expect(out.contains(" – "))
        #expect(out.contains("пойд+у"))
    }

    @Test func longWordDoesNotCrash() throws {
        try #require(InternalPipelineTests.artifactsPresent, "artifacts missing — skipping")
        let accentor = try #require(Self.makeRUAccent())
        let word = String(repeating: "а", count: 80)
        let out = try accentor.stress("\(word) мама", notation: .plusBeforeVowel)
        #expect(out == "\(word) м+ама")
    }

    @Test func cliticStressPredictionIsKept() throws {
        try #require(InternalPipelineTests.artifactsPresent, "artifacts missing — skipping")
        let accentor = try #require(Self.makeRUAccent())
        let out = try accentor.stress("На, держи кирпич.", notation: .plusBeforeVowel)
        #expect(out == "Н+а, держ+и кирп+ич.")
    }
}

from backend.rag.turkish import fts_match_query, normalize_tokens, turkish_lower


def test_turkish_lowercase_dotted_and_dotless_i():
    assert turkish_lower("İSTANBUL") == "istanbul"
    assert turkish_lower("IŞIK") == "ışık"
    # Python'un lower() fonksiyonu İ'yi "i + birleşik nokta" yapar; bu iz kalmamalı.
    assert "̇" not in turkish_lower("İzmir İNSAN")


def test_decomposed_capital_i_with_dot_is_composed_first():
    assert turkish_lower("İstanbul") == "istanbul"


def test_suffixed_forms_share_the_stem():
    assert normalize_tokens("raporu") == normalize_tokens("raporlarından")
    assert normalize_tokens("ışığı") == normalize_tokens("IŞIK")


def test_apostrophe_suffix_is_dropped():
    assert normalize_tokens("TCMB'nin") == ["tcmb"]
    assert normalize_tokens("Ankara’da") == normalize_tokens("Ankara")


def test_dotless_i_is_folded_so_english_capital_i_matches():
    assert normalize_tokens("Inflation") == normalize_tokens("inflation")


def test_other_turkish_letters_are_not_folded():
    assert normalize_tokens("şık") != normalize_tokens("sık")
    assert normalize_tokens("çok") != normalize_tokens("cok")


def test_ligatures_are_expanded():
    assert normalize_tokens("ﬁnans") == normalize_tokens("finans")


def test_fts_query_quotes_every_term_and_neutralizes_syntax():
    query = fts_match_query('rapor NEAR(a b) * - "x" : OR')
    assert query is not None
    terms = query.split(" OR ")
    assert all(t.startswith('"') and t.endswith('"') for t in terms)
    assert '"rapor"' in terms
    # Kullanıcının yazdığı OR / NEAR operatör değil, sıradan kelime olarak aranır.
    assert '"or"' in terms and '"near"' in terms


def test_fts_query_deduplicates_and_handles_empty_input():
    assert fts_match_query("rapor raporu raporlar") == '"rapor"'
    assert fts_match_query("?! ...") is None

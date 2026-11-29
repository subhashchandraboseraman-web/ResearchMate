"""Dedicated tests for ResearchMate RAG Question Answering requirements."""

from src.nlp.qa_engine import INSUFFICIENT_INFO_MESSAGE, answer_question_from_context
from src.nlp.vector_store import build_document_index, delete_document_index


def test_rag_qa_accuracy_attribution_filtering_and_refusal():
    doc_iot = 779001
    doc_med = 779002

    chunks_iot = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "The hybrid CNN-LSTM anomaly detector achieves 96.8% accuracy and 0.961 F1 score "
                "for smart-city structural health monitoring."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 11,
            "content": (
                "Predictive maintenance scheduling balances estimated failure risk, remaining useful "
                "life (RUL), and repair cost against available maintenance resources as a constrained "
                "optimization problem."
            ),
        },
    ]
    chunks_med = [
        {
            "chunk_index": 0,
            "page_number": 4,
            "content": (
                "MedGuard protects implantable cardiac monitors using lightweight ChaCha20 stream "
                "encryption within a 128 KB SRAM envelope on ARM Cortex-M4 microcontrollers."
            ),
        }
    ]

    try:
        build_document_index(doc_iot, "urban_iot_monitoring.pdf", chunks_iot)
        build_document_index(doc_med, "medguard_security.pdf", chunks_med)

        # 1. Answer accuracy + source attribution (PDF name, page number, and supporting passage)
        acc_res = answer_question_from_context(
            question="How are failure risk, RUL, and repair cost balanced against maintenance resources?",
            document_ids=[doc_iot],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert acc_res["is_grounded"] is True
        ans_low = acc_res["answer"].lower()
        assert any(
            term in ans_low
            for term in ("constrained optimization", "predictive maintenance scheduling", "balanced")
        )
        assert "urban_iot_monitoring.pdf" in acc_res["answer"]
        assert "Page 11" in acc_res["answer"]
        assert acc_res["sources"][0]["filename"] == "urban_iot_monitoring.pdf"
        assert acc_res["sources"][0]["page_number"] == 11
        assert "RUL" in acc_res["sources"][0]["excerpt"]

        # 2. Document-specific filtering must NOT retrieve chunks from other uploaded PDFs
        scoped_med = answer_question_from_context(
            question="What cipher and SRAM limit does MedGuard use?",
            document_ids=[doc_med],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert scoped_med["is_grounded"] is True
        assert "chacha20" in scoped_med["answer"].lower()
        assert "128" in scoped_med["answer"]
        assert all(s["filename"] == "medguard_security.pdf" for s in scoped_med["sources"])
        assert all(s["page_number"] == 4 for s in scoped_med["sources"])

        # Asking urban_iot question while scoped ONLY to doc_med must fail (not leak doc_iot)
        wrong_scope = answer_question_from_context(
            question="What accuracy did the hybrid CNN-LSTM anomaly detector achieve?",
            document_ids=[doc_med],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert wrong_scope["is_grounded"] is False
        assert INSUFFICIENT_INFO_MESSAGE in wrong_scope["answer"]

        # 3. All Processed Papers scope searches across both documents accurately
        all_scope = answer_question_from_context(
            question="What stream encryption and SRAM limit does MedGuard use?",
            document_ids=[doc_iot, doc_med],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert all_scope["is_grounded"] is True
        assert "chacha20" in all_scope["answer"].lower()
        assert all_scope["sources"][0]["filename"] == "medguard_security.pdf"
        assert all_scope["sources"][0]["page_number"] == 4

        # 4. Unanswered / out-of-scope questions refuse with exact message and avoid hallucinations
        for unanswerable_q in (
            "Who won the 2024 Formula 1 World Championship?",
            "What BLEU translation score did MedGuard achieve on WMT French-to-German?",
        ):
            refused = answer_question_from_context(
                question=unanswerable_q,
                document_ids=[doc_iot, doc_med],
                chunks_fallback=[],
                similarity_threshold=0.30,
            )
            assert refused["is_grounded"] is False
            assert INSUFFICIENT_INFO_MESSAGE in refused["answer"]
    finally:
        delete_document_index(doc_iot)
        delete_document_index(doc_med)


def test_security_threats_vulnerabilities_and_operational_impact_sections():
    doc_sec = 779003
    doc_partial = 779004

    chunks_sec = [
        {
            "chunk_index": 0,
            "page_number": 1,
            "content": (
                "Industrial Internet of Things (IIoT) devices face a vast attack surface and are "
                "easily compromised by sophisticated attacks. IIoT nodes have severe restrictions "
                "regarding processing power, memory, and energy, making heavy protocols like TLS 1.3 "
                "impossible. Legacy controllers prioritize availability over security and lack "
                "authentication, integrity, and confidentiality, creating real-world risks in "
                "manufacturing and energy processes."
            ),
        },
        {
            "chunk_index": 1,
            "page_number": 2,
            "content": (
                "Granjal et al. surveyed security mechanisms of IPv6-based IoT networks and noted "
                "drawbacks of IPsec and TLS against man-in-the-middle attacks on constrained nodes. "
                "Attack vectors include spoofing, denial of service, and unauthorized access to "
                "actuation and maintenance scheduling functions, threatening physical safety."
            ),
        },
    ]
    # Paper mentioning threats and vulnerabilities WITHOUT operational impact evidence
    chunks_partial = [
        {
            "chunk_index": 0,
            "page_number": 3,
            "content": (
                "Sensor networks are vulnerable due to tight RAM constraints and can suffer "
                "spoofing and packet replay attacks when authentication keys are missing."
            ),
        }
    ]

    try:
        build_document_index(doc_sec, "iiot_security_paper.pdf", chunks_sec)
        build_document_index(doc_partial, "partial_security_notes.pdf", chunks_partial)

        sec_res = answer_question_from_context(
            question="What are the major security threats and vulnerabilities in Industrial IoT networks?",
            document_ids=[doc_sec],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert sec_res["is_grounded"] is True
        ans = sec_res["answer"]
        assert "1. Security Threats" in ans
        assert "2. Security Vulnerabilities" in ans
        assert "3. Impact on Industrial Operations" in ans
        assert "iiot_security_paper.pdf" in ans
        assert "Supporting passage:" in ans

        # Never label IPsec/TLS as a standalone threat without failure/mechanism distinction
        threats_block = ans.split("2. Security Vulnerabilities")[0].lower()
        assert "threats\n   - ipsec and tls." not in threats_block
        assert any(
            term in threats_block
            for term in ("spoofing", "denial of service", "man-in-the-middle", "attacks", "compromised")
        )

        impact_block = ans.split("3. Impact on Industrial Operations")[1].lower()
        assert any(
            term in impact_block
            for term in ("physical safety", "actuation", "manufacturing", "real-world risks")
        )

        # Focused operational impact question must also succeed
        impact_res = answer_question_from_context(
            question="What is the impact of security threats on industrial operations?",
            document_ids=[doc_sec],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert impact_res["is_grounded"] is True
        assert any(
            term in impact_res["answer"].lower()
            for term in ("physical safety", "actuation", "manufacturing", "real-world")
        )
        assert impact_res["sources"][0]["filename"] == "iiot_security_paper.pdf"

        # When operational impact is absent in a document, section 3 explicitly states insufficient evidence
        partial_res = answer_question_from_context(
            question="What are the major security threats and vulnerabilities in sensor networks?",
            document_ids=[doc_partial],
            chunks_fallback=[],
            similarity_threshold=0.30,
        )
        assert partial_res["is_grounded"] is True
        partial_impact = partial_res["answer"].split("3. Impact on Industrial Operations")[1].lower()
        assert "insufficient evidence" in partial_impact
    finally:
        delete_document_index(doc_sec)
        delete_document_index(doc_partial)


def test_multi_dimension_decomposition_epistemic_tiers_and_citation_integrity():
    """Verify multi-dimension decomposition, background filtering, epistemic tiers, and refusal."""
    from src.nlp.qa_engine import _decompose_question_aspects

    doc_multi_sec = 779005
    doc_limited = 779006
    chunks_multi = [
        {
            "page_number": 1,
            "chunk_index": 0,
            "content": (
                "The Industrial Internet of Things originally coined in industry refers to the use of "
                "connected smart sensors across factories. Keywords: IIoT, cybersecurity, sensors."
            ),
        },
        {
            "page_number": 3,
            "chunk_index": 1,
            "content": (
                "Even one compromised sensor node can become a point of entry for spoofing, "
                "denial of service, and unauthorized access to physical safety interlocks, "
                "actuation controls, and maintenance scheduling functions."
            ),
        },
        {
            "page_number": 4,
            "chunk_index": 2,
            "content": (
                "Edge packet inspection protects packet confidentiality without modifying sensor firmware "
                "while keeping end-to-end latency within deterministic limits."
            ),
        },
        {
            "page_number": 5,
            "chunk_index": 3,
            "content": (
                "Unmitigated false alerts and compromised telemetry disrupt real-time industrial control "
                "workflows and incur operational downtime costs."
            ),
        },
    ]
    chunks_limited = [
        {
            "page_number": 1,
            "chunk_index": 0,
            "content": (
                "Lightweight authenticated encryption protects packet confidentiality and reduces key "
                "exchange overhead on constrained microcontroller links."
            ),
        }
    ]

    try:
        build_document_index(doc_multi_sec, "edge_iiot_impact.pdf", chunks_multi)
        build_document_index(doc_limited, "lightweight_crypto_only.pdf", chunks_limited)
        q_3d = (
            "Explain how cybersecurity attacks in Industrial IoT can affect "
            "physical safety, production operations, and maintenance scheduling."
        )
        aspects = _decompose_question_aspects(q_3d)
        assert [a[0] for a in aspects] == ["dimension", "dimension", "dimension"]
        assert [a[1] for a in aspects] == [
            "Physical Safety",
            "Production Operations",
            "Maintenance Scheduling",
        ]

        res_sec = answer_question_from_context(
            question=q_3d,
            document_ids=[doc_multi_sec],
            chunks_fallback=[],
            top_k=4,
            similarity_threshold=0.30,
        )
        assert res_sec["is_grounded"] is True
        ans = res_sec["answer"]
        assert "1. Physical Safety" in ans
        assert "2. Production Operations" in ans
        assert "3. Maintenance Scheduling" in ans
        assert "Direct statement from research paper(s)" in ans
        assert "originally coined" not in ans.lower()
        assert all(s["filename"] == "edge_iiot_impact.pdf" for s in res_sec["sources"])
        cited_pages = {s["page_number"] for s in res_sec["sources"]}
        assert 3 in cited_pages
        assert 1 not in cited_pages

        # Mixed availability: two supported dimensions + one completely absent ("cooling cost")
        res_mixed = answer_question_from_context(
            question="How does edge packet inspection affect packet confidentiality, latency, and cooling cost?",
            document_ids=[doc_multi_sec],
            chunks_fallback=[],
            top_k=4,
            similarity_threshold=0.30,
        )
        assert res_mixed["is_grounded"] is True
        mixed_ans = res_mixed["answer"]
        assert "1. Packet Confidentiality" in mixed_ans
        assert "2. Latency" in mixed_ans
        assert "3. Cooling Cost" in mixed_ans
        cooling_sec = mixed_ans.split("3. Cooling Cost")[1]
        assert "Information not available in uploaded documents" in cooling_sec

        # Completely unsupported paper for all 3 dimensions -> grounded=False refusal
        res_limited = answer_question_from_context(
            question=q_3d,
            document_ids=[doc_limited],
            chunks_fallback=[],
            top_k=4,
            similarity_threshold=0.30,
        )
        assert res_limited["is_grounded"] is False
        assert "sufficient information" in res_limited["answer"].lower()
    finally:
        delete_document_index(doc_multi_sec)
        delete_document_index(doc_limited)

from journal.build_manuscript_artifacts import select_pdf_build_mode


def test_select_pdf_build_mode_prefers_pandoc_xelatex_when_available():
    mode = select_pdf_build_mode(pandoc_path="/opt/bin/pandoc", xelatex_path="/opt/bin/xelatex")

    assert mode == "pandoc_xelatex"


def test_select_pdf_build_mode_falls_back_only_when_tools_missing():
    mode = select_pdf_build_mode(pandoc_path=None, xelatex_path="/opt/bin/xelatex")

    assert mode == "reportlab_fallback"

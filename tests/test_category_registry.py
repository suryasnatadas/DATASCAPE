"""
Unit tests for DATASCAPE Input Category Registry.
"""

from core.category_registry import (
    list_categories,
    get_category,
    category_for_extension,
    CATEGORY_ORDER,
)


def test_list_categories_count():
    assert len(list_categories()) == 6


def test_list_categories_order():
    keys = [c.key for c in list_categories()]
    assert keys == CATEGORY_ORDER


def test_category_keys():
    expected = {
        "graphs_numerical",
        "financial_market",
        "weather_environmental",
        "text_conversations",
        "images_documents",
        "networks_relationships",
    }
    assert {c.key for c in list_categories()} == expected


def test_get_category():
    cat = get_category("financial_market")
    assert cat.label == "Financial & Market Data"
    assert "csv" in cat.supported_formats
    assert "png" in cat.supported_formats


def test_get_category_unknown():
    try:
        get_category("nonexistent_category")
        assert False, "Should have raised KeyError"
    except KeyError:
        pass


def test_category_accepts_extension():
    cat = get_category("graphs_numerical")
    assert cat.accepts("csv") is True
    assert cat.accepts("pdf") is True
    assert cat.accepts("xyz") is False


def test_text_category_accepts_txt():
    cat = get_category("text_conversations")
    assert cat.accepts("txt") is True
    assert cat.accepts("xlsx") is False  # xlsx not supported for text category


def test_images_category_accepts_image_formats():
    cat = get_category("images_documents")
    assert cat.accepts("png") is True
    assert cat.accepts("jpg") is True
    assert cat.accepts("jpeg") is True
    assert cat.accepts("pdf") is True


def test_category_for_extension_png():
    keys = category_for_extension("png")
    # PNG is accepted by graphs, financial, weather, text, images, networks
    assert "graphs_numerical" in keys
    assert "financial_market" in keys
    assert "weather_environmental" in keys
    assert "text_conversations" in keys
    assert "images_documents" in keys
    assert "networks_relationships" in keys


def test_category_for_extension_txt():
    keys = category_for_extension("txt")
    assert "text_conversations" in keys
    assert "graphs_numerical" not in keys  # graphs doesn't list txt (uses json/csv/xlsx)
    # Actually graphs supports json/csv/xls only per registry + media. Check:
    assert "images_documents" not in keys


def test_category_labels_nonempty():
    for cat in list_categories():
        assert cat.label
        assert cat.description
        assert len(cat.supported_formats) > 0

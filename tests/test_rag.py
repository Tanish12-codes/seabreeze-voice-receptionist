import pytest

from config import settings
from rag.hybrid import HybridIndex, load_chunks, rrf, tokenize
from db.database import ensure_seeded
from tests.conftest import NOW


@pytest.fixture(scope="session")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("rag") / "h.db"
    ensure_seeded(path, NOW.date())
    return HybridIndex(load_chunks(settings.faq_path, path))


@pytest.mark.parametrize("query, title", [
    ("check in time", "Check-in time"),
    ("when do I have to leave the room", "Check-out time"),
    ("can I bring my dog", "Pets"),
    ("is wifi free", "Wi-Fi and internet"),
    ("cancellation policy", "Cancellation and refund policy"),
    ("will I get my money back if I cancel", "Cancellation and refund policy"),
    ("airport pickup cost", "Airport pickup and taxi"),
    ("which ID do I need, is Aadhaar ok", "ID proof required"),
    ("extra mattress for my child", "Extra bed"),
    ("swimming pool timings", "Swimming pool"),
    ("veg food options", "Restaurant"),
    ("can I pay with UPI", "Payment methods"),
    ("things to see nearby", "Forts and sightseeing"),
    ("what rooms do you have and rates", "Room types and rates"),
    ("where can I park my car", "Parking"),
    ("hotel address", "Address"),
])
def test_right_passage_is_in_top_3(index, query, title):
    assert title in [r["title"] for r in index.search(query)["results"]]


@pytest.mark.parametrize("query", [
    "who won the cricket world cup", "write python code", "helicopter landing pad", "stock price of Tesla",
    "casino poker table"])
def test_unknown_topics_are_not_found(index, query):
    assert index.search(query)["found"] is False


def test_empty_query(index):
    assert index.search("  ")["found"] is False


def test_rrf_prefers_items_both_lists_agree_on():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0] == 2


def test_tokenize_unifies_spellings():
    assert tokenize("Check-in Wi-Fi pets") == tokenize("check in wifi pet")

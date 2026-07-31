from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv
from google import genai
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ================================================================
# ENVIRONMENT VARIABLES
# ================================================================

# Load secret values from the .env file.
load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite",
).strip()


# ================================================================
# PROJECT SETTINGS
# ================================================================

# NewsAPI has no single "world" country option.
# We collect headlines from several international news feeds.
WORLD_COUNTRIES = [
    "us",  # United States
    "gb",  # United Kingdom
    "in",  # India
    "au",  # Australia
    "ca",  # Canada
    "sg",  # Singapore
    "za",  # South Africa
]

# Number of headlines requested from each country.
HEADLINES_PER_COUNTRY = 15

# Limit the number of articles sent to Gemini.
MAX_CANDIDATE_ARTICLES = 80

# Number of final headlines to display.
MAX_SELECTED_HEADLINES = 10

# Requests timeout:
# 10 seconds to connect and 60 seconds to receive the response.
REQUEST_TIMEOUT = (10, 60)


# ================================================================
# VALIDATION
# ================================================================

def check_api_keys() -> None:
    """Stop the program when an API key is missing."""

    missing_keys: list[str] = []

    if not NEWS_API_KEY:
        missing_keys.append("NEWS_API_KEY")

    if not GEMINI_API_KEY:
        missing_keys.append("GEMINI_API_KEY")

    if missing_keys:
        raise ValueError(
            "Missing API key(s) in the .env file: "
            + ", ".join(missing_keys)
        )


# ================================================================
# TEXT HELPERS
# ================================================================

def clean_one_line(text: str) -> str:
    """Remove extra spaces and line breaks from text."""

    return re.sub(r"\s+", " ", text).strip()


def normalize_title(title: str) -> str:
    """
    Create a simplified version of a title.

    This is used only for detecting duplicate headlines.
    """

    normalized = title.casefold()
    normalized = re.sub(r"[^a-z0-9\s]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized.strip()


def remove_code_fences(text: str) -> str:
    """Remove Markdown code fences if Gemini adds them."""

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned,
    )

    return cleaned.strip()


def parse_datetime(value: str) -> datetime:
    """
    Convert a NewsAPI timestamp into a datetime object.

    Invalid or missing dates are placed at the end of the list.
    """

    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)

    try:
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)


def format_datetime(value: str) -> str:
    """Create a readable local date and time."""

    if not value:
        return "Time unavailable"

    try:
        published_time = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

        local_time = published_time.astimezone()

        return local_time.strftime(
            "%d %b %Y, %I:%M %p"
        )

    except ValueError:
        return value


# ================================================================
# REQUEST SESSION WITH RETRIES
# ================================================================

def create_requests_session() -> requests.Session:
    """
    Create a requests session that automatically retries
    temporary connection and server errors.
    """

    retry_strategy = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=2,
        status_forcelist=[
            429,
            500,
            502,
            503,
            504,
        ],
        allowed_methods=frozenset(["GET"]),
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session = requests.Session()

    session.mount(
        "https://",
        adapter,
    )

    session.mount(
        "http://",
        adapter,
    )

    return session


# ================================================================
# NEWSAPI
# ================================================================

def fetch_news() -> list[dict]:
    """
    Fetch breaking headlines from several countries.

    The results are combined, cleaned, deduplicated and sorted
    from newest to oldest.
    """

    endpoint = "https://newsapi.org/v2/top-headlines"

    headers = {
        "X-Api-Key": NEWS_API_KEY,
    }

    session = create_requests_session()

    all_articles: list[dict] = []

    seen_titles: set[str] = set()
    seen_urls: set[str] = set()

    successful_countries = 0

    print("Searching important world headlines...")

    for country in WORLD_COUNTRIES:
        print(
            f"  Checking {country.upper()} headlines..."
        )

        params = {
            "country": country,
            "pageSize": HEADLINES_PER_COUNTRY,
            "page": 1,
        }

        try:
            response = session.get(
                endpoint,
                params=params,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            data = response.json()

            if data.get("status") != "ok":
                print(
                    f"  NewsAPI returned an error for "
                    f"{country.upper()}: "
                    f"{data.get('message', 'Unknown error')}"
                )
                continue

            successful_countries += 1

        except requests.RequestException as error:
            print(
                f"  Could not fetch headlines for "
                f"{country.upper()}: {error}"
            )
            continue

        for article in data.get("articles", []):
            title = clean_one_line(
                article.get("title") or ""
            )

            description = clean_one_line(
                article.get("description") or ""
            )

            url = (
                article.get("url") or ""
            ).strip()

            published_at = (
                article.get("publishedAt") or ""
            ).strip()

            source_information = (
                article.get("source") or {}
            )

            source = clean_one_line(
                source_information.get("name")
                or "Unknown source"
            )

            # Ignore incomplete articles.
            if not title or not url:
                continue

            # NewsAPI sometimes returns removed records.
            if title == "[Removed]":
                continue

            normalized_title = normalize_title(title)

            # Prevent duplicate URLs and exact duplicate titles.
            if url in seen_urls:
                continue

            if normalized_title in seen_titles:
                continue

            seen_urls.add(url)
            seen_titles.add(normalized_title)

            all_articles.append(
                {
                    "title": title,
                    "description": description,
                    "source": source,
                    "published_at": published_at,
                    "url": url,
                    "country_feed": country.upper(),
                }
            )

    if successful_countries == 0:
        raise RuntimeError(
            "NewsAPI did not return results from any country."
        )

    if not all_articles:
        raise RuntimeError(
            "No usable world-news articles were received."
        )

    # Sort newest articles first.
    all_articles.sort(
        key=lambda article: parse_datetime(
            article["published_at"]
        ),
        reverse=True,
    )

    # Avoid sending an unnecessarily large prompt to Gemini.
    candidate_articles = all_articles[
        :MAX_CANDIDATE_ARTICLES
    ]

    print(
        f"\nCollected "
        f"{len(candidate_articles)} unique candidate articles."
    )

    return candidate_articles


# ================================================================
# GEMINI SELECTION
# ================================================================

def extract_selection_json(
    response_text: str,
) -> dict:
    """
    Extract a JSON object from Gemini's response.

    This handles both clean JSON and responses containing
    additional Markdown formatting.
    """

    cleaned_response = remove_code_fences(
        response_text
    )

    try:
        return json.loads(cleaned_response)

    except json.JSONDecodeError:
        json_match = re.search(
            r"\{.*\}",
            cleaned_response,
            flags=re.DOTALL,
        )

        if not json_match:
            raise

        return json.loads(
            json_match.group(0)
        )


def select_headlines_with_gemini(
    articles: list[dict],
) -> list[dict]:
    """
    Ask Gemini to select the most important world-news stories.

    Gemini returns article numbers only. The original title,
    source and URL are then retrieved from the NewsAPI data.
    """

    if not articles:
        return []

    number_to_select = min(
        MAX_SELECTED_HEADLINES,
        len(articles),
    )

    candidate_lines: list[str] = []

    for index, article in enumerate(articles):
        description = article["description"]

        if not description:
            description = "No description available."

        candidate_lines.append(
            (
                f"{index}. "
                f"Title: {article['title']} | "
                f"Source: {article['source']} | "
                f"Published: {article['published_at']} | "
                f"Country feed: "
                f"{article['country_feed']} | "
                f"Description: {description}"
            )
        )

    candidate_text = "\n".join(
        candidate_lines
    )

    prompt = f"""
You are an experienced international news editor.

Select exactly {number_to_select} of the most important,
recent and globally significant news stories from the
candidate articles below.

Selection priorities:

1. Major international politics and diplomacy
2. Wars, conflicts, peace efforts and global security
3. Important economic, financial and business developments
4. Natural disasters and humanitarian emergencies
5. Major health, science and technology developments
6. Significant laws, court decisions and government policies
7. Major events affecting a large number of people
8. Globally important sports or cultural events when relevant
9. Geographic diversity across different parts of the world
10. Credible and recognizable news sources

Important rules:

- Select exactly {number_to_select} article numbers.
- Prioritize importance and public interest, not only recency.
- Avoid selecting several articles about the same event.
- Do not focus specifically on artificial intelligence.
- Do not rewrite or summarize any headline.
- Use only article numbers from the candidate list.
- Return only one valid JSON object.
- Do not include Markdown or explanations.

Required response format:

{{"selected_indices": [0, 4, 7]}}

Candidate articles:

{candidate_text}
""".strip()

    print(
        "\nAsking Gemini to select the "
        "10 most important stories..."
    )

    client = genai.Client(
        api_key=GEMINI_API_KEY
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )

    if not response.text:
        raise RuntimeError(
            "Gemini returned an empty response."
        )

    selection = extract_selection_json(
        response.text
    )

    raw_indices = selection.get(
        "selected_indices",
        [],
    )

    valid_indices: list[int] = []
    seen_indices: set[int] = set()

    for value in raw_indices:
        if not isinstance(value, int):
            continue

        if value < 0 or value >= len(articles):
            continue

        if value in seen_indices:
            continue

        seen_indices.add(value)
        valid_indices.append(value)

        if len(valid_indices) == number_to_select:
            break

    # When Gemini returns fewer than ten valid numbers,
    # fill the remaining positions with the newest articles.
    if len(valid_indices) < number_to_select:
        for index in range(len(articles)):
            if index in seen_indices:
                continue

            seen_indices.add(index)
            valid_indices.append(index)

            if len(valid_indices) == number_to_select:
                break

    if not valid_indices:
        raise RuntimeError(
            "Gemini did not return valid article numbers."
        )

    return [
        articles[index]
        for index in valid_indices[:number_to_select]
    ]


# ================================================================
# OUTPUT
# ================================================================

def display_headlines(
    selected_articles: list[dict],
) -> None:
    """
    Display the selected headlines with clickable article URLs.
    """

    current_time = datetime.now().astimezone()

    print("\n" + "=" * 80)
    print("TODAY'S TOP 10 WORLD NEWS HEADLINES")
    print(
        current_time.strftime(
            "%A, %d %B %Y"
        )
    )
    print("=" * 80)

    if not selected_articles:
        print("No headlines were found.")
        return

    for number, article in enumerate(
        selected_articles,
        start=1,
    ):
        print(
            f"\n{number}. {article['title']}"
        )

        print(
            f"   Source: {article['source']}"
        )

        print(
            "   Published: "
            f"{format_datetime(article['published_at'])}"
        )

        print(
            f"   Read full article: {article['url']}"
        )

    print("\n" + "=" * 80)

    print(
        "Tip: Hold Ctrl and click a URL in the "
        "VS Code terminal to open the article."
    )

    print("=" * 80)


# ================================================================
# MAIN WORKFLOW
# ================================================================

def main() -> None:
    """Run the complete world-news workflow."""

    print("Starting World News Agent...\n")

    check_api_keys()

    articles = fetch_news()

    try:
        selected_articles = (
            select_headlines_with_gemini(
                articles
            )
        )

    except Exception as error:
        # Safe fallback:
        # display the ten newest NewsAPI articles.
        print(
            f"\nGemini selection failed: {error}"
        )

        print(
            "Displaying the newest NewsAPI "
            "headlines instead."
        )

        selected_articles = articles[
            :MAX_SELECTED_HEADLINES
        ]

    display_headlines(
        selected_articles
    )


# ================================================================
# PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":
    try:
        main()

    except requests.HTTPError as error:
        print("\nNewsAPI request failed.")

        if error.response is not None:
            print(
                "Status code: "
                f"{error.response.status_code}"
            )

            print(
                error.response.text
            )

    except requests.RequestException as error:
        print(
            "\nInternet or NewsAPI "
            f"connection error: {error}"
        )

    except KeyboardInterrupt:
        print(
            "\nProgram stopped by the user."
        )

    except Exception as error:
        print(
            f"\nProgram error: {error}"
        )
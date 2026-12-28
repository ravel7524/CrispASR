// core/num2words_en.h — spell English numbers out before phonemization.
//
// Every builtin-G2P consumer (kokoro, piper, …) looked words up in a
// pronunciation dictionary and fell back to letter-to-sound rules. Digits are
// in neither, so a numeric token produced NO phonemes at all and the word
// vanished from the audio — "…with 82 million parameters" was spoken as
// "…with million parameters" (#316). Nothing errored; the number was simply
// gone.
//
// The spec here is misaki's, Kokoro's own G2P, read off its behaviour rather
// than guessed — including the parts that are not obvious:
//
//   82        eighty two            1000     one thousand
//   101       one hundred one       1005     one thousand five
//   1100      eleven hundred        1090     ten ninety
//   1984      nineteen eighty four  1900     nineteen hundred
//   2026      twenty twenty six     2100     twenty one hundred
//   9999      ninety nine ninety nine        12345  twelve thousand three
//                                                   hundred forty five
//   3.14      three point one four  1,000    one thousand
//   1st       first                 -5       minus five
//   50%       fifty percent         $20      twenty dollars
//
// So a four-digit number is read as a YEAR (pair of two-digit halves) unless
// its last two digits are 00 (→ "<hi> hundred", or a plain cardinal when it is
// a whole thousand) or below 10 (→ plain cardinal). Five digits and up are
// always cardinal. Getting that wrong is audible: "twelve thirty four" vs "one
// thousand two hundred thirty four".
//
// Weight-free and header-only — tests/test-num2words-en.cpp covers it without a
// model, and the table above is the test's expectation list.

#pragma once

#include "core/currency_symbols.h" // #316: the unit beside the number

#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

namespace core_num2words_en {

namespace detail {

inline const char* const kOnes[20] = {"zero",     "one",     "two",     "three",     "four",     "five",    "six",
                                      "seven",    "eight",   "nine",    "ten",       "eleven",   "twelve",  "thirteen",
                                      "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"};
inline const char* const kTens[10] = {"",      "",      "twenty",  "thirty", "forty",
                                      "fifty", "sixty", "seventy", "eighty", "ninety"};

inline void append_word(std::string& out, const std::string& w) {
    if (!out.empty() && out.back() != ' ')
        out += ' ';
    out += w;
}

// 0..999 → words.
inline void under_thousand(std::string& out, int64_t n) {
    if (n >= 100) {
        append_word(out, kOnes[n / 100]);
        append_word(out, "hundred");
        n %= 100;
        if (n == 0)
            return;
    }
    if (n < 20) {
        append_word(out, kOnes[n]);
        return;
    }
    std::string t = kTens[n / 10];
    if (n % 10)
        t += std::string(" ") + kOnes[n % 10];
    append_word(out, t);
}

} // namespace detail

// Plain cardinal for any non-negative integer up to ~10^15.
inline std::string cardinal(int64_t n) {
    if (n == 0)
        return "zero";
    std::string out;
    if (n < 0) {
        out = "minus";
        n = -n;
    }
    struct Scale {
        int64_t value;
        const char* name;
    };
    static const Scale scales[] = {
        {1000000000000LL, "trillion"}, {1000000000LL, "billion"}, {1000000LL, "million"}, {1000LL, "thousand"}};
    for (const auto& s : scales) {
        if (n >= s.value) {
            detail::under_thousand(out, n / s.value);
            detail::append_word(out, s.name);
            n %= s.value;
        }
    }
    if (n > 0)
        detail::under_thousand(out, n);
    return out;
}

// A four-digit integer the way misaki reads it (see the header table). Callers
// use this for bare 4-digit tokens; everything else goes through cardinal().
inline std::string four_digit(int64_t n) {
    const int64_t hi = n / 100, lo = n % 100;
    if (lo == 0) {
        // 1000/2000 stay cardinal; 1100/1900/2100 become "<hi> hundred".
        if (n % 1000 == 0)
            return cardinal(n);
        return cardinal(hi) + " hundred";
    }
    if (lo < 10)
        return cardinal(n); // 1005 → "one thousand five", never "ten five"
    return cardinal(hi) + " " + cardinal(lo);
}

// "first", "second", … for <digits>st/nd/rd/th.
inline std::string ordinal(int64_t n) {
    std::string c = cardinal(n);
    size_t sp = c.find_last_of(' ');
    std::string head = (sp == std::string::npos) ? "" : c.substr(0, sp + 1);
    std::string last = (sp == std::string::npos) ? c : c.substr(sp + 1);
    struct Irr {
        const char* from;
        const char* to;
    };
    static const Irr irr[] = {{"one", "first"},          {"two", "second"},       {"three", "third"},
                              {"five", "fifth"},         {"eight", "eighth"},     {"nine", "ninth"},
                              {"twelve", "twelfth"},     {"twenty", "twentieth"}, {"thirty", "thirtieth"},
                              {"forty", "fortieth"},     {"fifty", "fiftieth"},   {"sixty", "sixtieth"},
                              {"seventy", "seventieth"}, {"eighty", "eightieth"}, {"ninety", "ninetieth"}};
    for (const auto& r : irr)
        if (last == r.from)
            return head + r.to;
    // Compound tens ("twenty one" → "twenty first") already split above.
    return head + last + "th";
}

namespace detail {

inline bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

// Digit-by-digit, for the fractional part of a decimal.
inline std::string digits_each(const std::string& s) {
    std::string out;
    for (char c : s)
        if (is_digit(c))
            append_word(out, kOnes[c - '0']);
    return out;
}

inline const char* const kMonths[13] = {"",     "January", "February",  "March",   "April",    "May",     "June",
                                        "July", "August",  "September", "October", "November", "December"};

inline int parse_uint(const std::string& s, size_t pos, size_t len) {
    int v = 0;
    for (size_t k = 0; k < len; ++k)
        v = v * 10 + (s[pos + k] - '0');
    return v;
}

inline size_t match_range_dash(const std::string& text, size_t i) {
    const size_t n = text.size();
    size_t dlen = 0;
    if (i < n && text[i] == '-') {
        dlen = 1;
    } else if (i + 2 < n && (unsigned char)text[i] == 0xE2 && (unsigned char)text[i + 1] == 0x80 &&
               (unsigned char)text[i + 2] == 0x93) {
        dlen = 3;
    }
    if (dlen == 0)
        return 0;
    const size_t next = i + dlen;
    if (next < n && is_digit(text[next]))
        return dlen;
    size_t sym_len = 0;
    if (core_currency::at_postfix(text, next, sym_len) != core_currency::sym::none && next + sym_len < n &&
        is_digit(text[next + sym_len]))
        return dlen;
    return 0;
}

// One endpoint of a possible range: digits with this language's separators.
struct range_endpoint {
    double value = 0.0;
    size_t digits = 0;
    size_t end = 0;
    bool plain = true;         // digits only, no separators
    bool leading_zero = false; // "030", but not "0" or a decimal
};

inline range_endpoint parse_range_endpoint(const std::string& text, size_t p) {
    const size_t n = text.size();
    range_endpoint e;
    e.leading_zero = p + 1 < n && text[p] == '0' && is_digit(text[p + 1]);
    double scale = 0.0;
    while (p < n) {
        if (is_digit(text[p])) {
            const int d = text[p] - '0';
            if (scale > 0.0) {
                e.value += d * scale;
                scale /= 10.0;
            } else {
                e.value = e.value * 10.0 + d;
            }
            ++e.digits;
        } else if ((text[p] == ',' || text[p] == '.') && p + 1 < n && is_digit(text[p + 1])) {
            e.plain = false;
            if (text[p] == '.')
                scale = 0.1;
        } else {
            break;
        }
        ++p;
    }
    e.end = p;
    return e;
}

// A dash between two numbers is only spoken as a range when it reads as one.
// Phone numbers ("555-1234", "030-123456"), ISBNs and other dash chains, and
// scores ("3-2") keep their dash. `start` is the left number, `i` the dash.
inline size_t match_numeric_range(const std::string& text, size_t start, size_t i) {
    const size_t dlen = match_range_dash(text, i);
    if (dlen == 0)
        return 0;
    if (start >= 2 && text[start - 1] == '-' && is_digit(text[start - 2]))
        return 0;
    if (start >= 4 && text.compare(start - 3, 3, "\xe2\x80\x93") == 0 && is_digit(text[start - 4]))
        return 0;
    size_t r = i + dlen;
    if (!is_digit(text[r])) {
        size_t sym_len = 0;
        core_currency::at_postfix(text, r, sym_len);
        r += sym_len;
    }
    const range_endpoint a = parse_range_endpoint(text, start);
    const range_endpoint b = parse_range_endpoint(text, r);
    if (b.end < text.size() && text[b.end] == ':')
        return dlen; // "3-5:30"
    if (match_range_dash(text, b.end) > 0)
        return 0;
    if (a.leading_zero || b.leading_zero || b.value <= a.value || b.digits > a.digits + 3)
        return 0;
    // "737-800" is a Boeing, not a range.
    if (a.plain && b.plain && a.digits == 3 && b.digits == 3 && text[start] == '7' && text[start + 2] == '7' &&
        text.compare(b.end - 2, 2, "00") == 0)
        return 0;
    // NNN-NNNN is a local phone number unless both ends are round ("800-1200").
    if (a.plain && b.plain && a.digits == 3 && b.digits == 4 && (text[a.end - 1] != '0' || text[b.end - 1] != '0'))
        return 0;
    return dlen;
}

// Only fractions people read as fractions. "24/7", "9/11", "4/4" and dates
// such as "12/25" keep their existing reading.
inline bool is_spoken_fraction(int num, int den) {
    switch (den) {
    case 2:
    case 3:
    case 4:
        return num >= 1 && num % den != 0;
    case 5:
    case 6:
    case 8:
    case 10:
    case 16:
        return num >= 1 && num < den;
    default:
        return false;
    }
}

// "On 5/6 we met", "due 3/4": a date after one of these words, unless an "of" follows ("on 3/4 of the days").
inline bool reads_as_date(const std::string& text, size_t start, size_t end) {
    if (start < 2 || text[start - 1] != ' ' || text.compare(end, 4, " of ") == 0)
        return false;
    size_t w = start - 1;
    std::string word;
    while (w > 0 && std::isalpha((unsigned char)text[w - 1]))
        word.insert(word.begin(), (char)std::tolower((unsigned char)text[--w]));
    for (const char* before : {"on", "since", "until", "till", "due"})
        if (word == before)
            return true;
    return false;
}

// Length of a written-out currency at `i` ("19.99 dollars"). "pounds" is left
// out: it is as often a weight.
inline size_t match_currency_name(const std::string& text, size_t i, core_currency::sym& cs) {
    struct name {
        const char* word;
        size_t len;
        core_currency::sym cs;
    };
    static const name names[] = {{"dollars", 7, core_currency::sym::usd}, {"euros", 5, core_currency::sym::eur}};
    for (const name& c : names) {
        const size_t e = i + c.len;
        if (text.compare(i, c.len, c.word) == 0 &&
            (e == text.size() || (!std::isalnum((unsigned char)text[e]) && (unsigned char)text[e] < 0x80))) {
            cs = c.cs;
            return c.len;
        }
    }
    return 0;
}

// True when a '.', ',' or ':' at `i` continues a number ("1/2.5") rather than
// ending the sentence or clause ("1/2.").
inline bool continues_number(const std::string& text, size_t i) {
    return i + 1 < text.size() && (text[i] == '.' || text[i] == ',' || text[i] == ':') && is_digit(text[i + 1]);
}

inline bool followed_by_ampm(const std::string& text, size_t i) {
    const size_t n = text.size();
    while (i < n && text[i] == ' ')
        ++i;
    if (i + 2 <= n) {
        const char a = (char)std::tolower((unsigned char)text[i]);
        const char b = (char)std::tolower((unsigned char)text[i + 1]);
        if ((a == 'a' || a == 'p') && b == 'm' && (i + 2 == n || !std::isalnum((unsigned char)text[i + 2])))
            return true;
    }
    if (i + 4 <= n) {
        const char a = (char)std::tolower((unsigned char)text[i]);
        const char c = (char)std::tolower((unsigned char)text[i + 2]);
        if ((a == 'a' || a == 'p') && text[i + 1] == '.' && c == 'm' && text[i + 3] == '.' &&
            (i + 4 == n || !std::isalnum((unsigned char)text[i + 4])))
            return true;
    }
    return false;
}

inline bool followed_by_time_range(const std::string& text, size_t i) {
    const size_t dlen = match_range_dash(text, i);
    if (dlen == 0)
        return false;
    size_t p = i + dlen;
    const size_t n = text.size();
    size_t h = 0;
    while (p < n && is_digit(text[p]) && h < 3) {
        ++p;
        ++h;
    }
    return h >= 1 && h <= 2 && p + 3 <= n && text[p] == ':' && is_digit(text[p + 1]) && is_digit(text[p + 2]);
}

} // namespace detail

// Currency unit as it is SPOKEN, after the amount.
inline std::string currency_word(core_currency::sym s, bool one) {
    switch (s) {
    case core_currency::sym::eur:
        return one ? "euro" : "euros";
    case core_currency::sym::usd:
        return one ? "dollar" : "dollars";
    case core_currency::sym::gbp:
        return one ? "pound" : "pounds";
    case core_currency::sym::jpy:
        return "yen"; // invariable in English
    default:
        return std::string();
    }
}

// Rewrite every numeric token in `text` as words, leaving the rest untouched.
// Handles a leading -, thousands separators, decimals, ordinal suffixes, a
// trailing %, and a leading $.
inline std::string expand(const std::string& text) {
    using detail::is_digit;
    std::string out;
    out.reserve(text.size() + 32);
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        if (!is_digit(text[i])) {
            out += text[i++];
            continue;
        }
        // Only treat this as a number if it starts a token — otherwise leave
        // alphanumerics like "mp3" or "x64" for the existing token rules.
        // isalNUM, not isalpha: in "x64" the '6' is skipped for having an alpha
        // predecessor, and the '4' must then be skipped too — with isalpha it
        // saw a digit before it, called itself a token start, and produced
        // "x6 four".
        const bool at_token_start = (i == 0) || !(std::isalnum((unsigned char)text[i - 1]) || text[i - 1] == '\'');
        if (!at_token_start) {
            out += text[i++];
            continue;
        }

        const size_t start = i;

        // 1. ISO date YYYY-MM-DD (checked before ranges so '-' is not read as "to").
        if (i + 10 <= n && is_digit(text[i]) && is_digit(text[i + 1]) && is_digit(text[i + 2]) &&
            is_digit(text[i + 3]) && text[i + 4] == '-' && is_digit(text[i + 5]) && is_digit(text[i + 6]) &&
            text[i + 7] == '-' && is_digit(text[i + 8]) && is_digit(text[i + 9]) &&
            (i + 10 == n || (!is_digit(text[i + 10]) && text[i + 10] != '-'))) {
            const int yr = detail::parse_uint(text, i, 4);
            const int mo = detail::parse_uint(text, i + 5, 2);
            const int dy = detail::parse_uint(text, i + 8, 2);
            if (yr >= 1000 && yr <= 2999 && mo >= 1 && mo <= 12 && dy >= 1 && dy <= 31) {
                detail::append_word(out, std::string(detail::kMonths[mo]) + " " + ordinal(dy) + " " + four_digit(yr));
                i += 10;
                continue;
            }
        }

        // 2. Clock time H(H):MM (e.g. "2:30 PM", "08:05", "3:00-5:30 PM").
        if (start == 0 || text[start - 1] != ':') {
            size_t p = i;
            while (p < n && is_digit(text[p]) && p - i < 3)
                ++p;
            const size_t hlen = p - i;
            if (hlen >= 1 && hlen <= 2 && p + 3 <= n && text[p] == ':' && is_digit(text[p + 1]) &&
                is_digit(text[p + 2]) && (p + 3 == n || (!is_digit(text[p + 3]) && text[p + 3] != ':'))) {
                const int hr = detail::parse_uint(text, i, hlen);
                const int mn = detail::parse_uint(text, p + 1, 2);
                if (hr >= 0 && hr <= 23 && mn >= 0 && mn <= 59) {
                    i = p + 3;
                    std::string words;
                    if (mn == 0) {
                        if (detail::followed_by_ampm(text, i) || detail::followed_by_time_range(text, i))
                            words = cardinal(hr);
                        else if (hr == 0)
                            words = "midnight";
                        else
                            words = cardinal(hr) + " o'clock";
                    } else if (mn < 10) {
                        words = cardinal(hr) + " oh " + cardinal(mn);
                    } else {
                        words = cardinal(hr) + " " + cardinal(mn);
                    }
                    detail::append_word(out, words);
                    if (const size_t dlen = detail::match_range_dash(text, i); dlen > 0) {
                        out += " to";
                        i += dlen;
                    }
                    continue;
                }
            }
        }

        // 3. Common fractions N/D (e.g. "1/2" -> "one half", "3/4" -> "three quarters").
        if (start == 0 ||
            (text[start - 1] != '/' && text[start - 1] != '.' && text[start - 1] != ',' && text[start - 1] != ':')) {
            size_t p = i;
            while (p < n && is_digit(text[p]) && p - i < 3)
                ++p;
            const size_t nlen = p - i;
            if (nlen >= 1 && nlen <= 2 && p + 1 < n && text[p] == '/' && is_digit(text[p + 1])) {
                size_t dp = p + 1;
                while (dp < n && is_digit(text[dp]) && dp - (p + 1) < 3)
                    ++dp;
                const size_t dlen = dp - (p + 1);
                const bool clean_end = (dp == n) || (!std::isalnum((unsigned char)text[dp]) && text[dp] != '/' &&
                                                     !detail::continues_number(text, dp));
                if (dlen >= 1 && dlen <= 2 && clean_end) {
                    const int num = detail::parse_uint(text, i, nlen);
                    const int den = detail::parse_uint(text, p + 1, dlen);
                    if (detail::is_spoken_fraction(num, den) && !detail::reads_as_date(text, start, dp)) {
                        std::string words;
                        if (den == 2) {
                            words = (num == 1) ? "one half" : cardinal(num) + " halves";
                        } else if (den == 4) {
                            words = (num == 1) ? "one quarter" : cardinal(num) + " quarters";
                        } else {
                            words = cardinal(num) + " " + ordinal(den) + (num > 1 ? "s" : "");
                        }
                        detail::append_word(out, words);
                        i = dp;
                        continue;
                    }
                }
            }
        }

        std::string int_part;
        while (i < n && (is_digit(text[i]) || (text[i] == ',' && i + 1 < n && is_digit(text[i + 1])))) {
            if (text[i] != ',')
                int_part += text[i];
            i++;
        }
        std::string frac_part;
        if (i < n && text[i] == '.' && i + 1 < n && is_digit(text[i + 1])) {
            i++;
            while (i < n && is_digit(text[i]))
                frac_part += text[i++];
        }
        // Ordinal suffix directly attached: 1st, 2nd, 3rd, 4th.
        bool is_ordinal = false;
        if (frac_part.empty() && i + 1 < n) {
            const char a = (char)std::tolower((unsigned char)text[i]);
            const char b = (char)std::tolower((unsigned char)text[i + 1]);
            if ((a == 's' && b == 't') || (a == 'n' && b == 'd') || (a == 'r' && b == 'd') || (a == 't' && b == 'h')) {
                is_ordinal = true;
                i += 2;
            }
        }

        // Guard against absurd lengths (phone numbers, hashes): read those
        // digit-by-digit rather than inventing a quadrillion.
        if (int_part.size() > 15) {
            detail::append_word(out, detail::digits_each(int_part));
            continue;
        }
        int64_t value = 0;
        for (char c : int_part)
            value = value * 10 + (c - '0');

        std::string words;
        if (is_ordinal) {
            words = ordinal(value);
        } else if (!frac_part.empty()) {
            words = cardinal(value) + " point " + detail::digits_each(frac_part);
        } else if (int_part.size() == 4 && int_part[0] != '0') {
            words = four_digit(value);
        } else {
            words = cardinal(value);
        }

        // Trailing '%' or prefix/postfix currency unit (take currency prefix before
        // checking sign so "-$2.50" and "+$5" work alongside "-5" and "+15%").
        bool is_percent = false;
        core_currency::sym cs = core_currency::sym::none;
        if (i < n && text[i] == '%') {
            is_percent = true;
            i++;
        } else {
            size_t sym_len = 0;
            cs = core_currency::at_postfix(text, i, sym_len);
            if (cs == core_currency::sym::none && i + 1 < n && text[i] == ' ')
                cs = core_currency::at_postfix(text, i + 1, sym_len);
            if (cs == core_currency::sym::none && frac_part.size() == 2 && i + 1 < n && text[i] == ' ')
                sym_len = detail::match_currency_name(text, i + 1, cs);
            if (cs != core_currency::sym::none) {
                i += sym_len + (text[i] == ' ' ? 1 : 0);
            } else {
                cs = core_currency::take_prefix(out);
            }
        }

        bool negative = false;
        bool positive = false;
        if (!out.empty() && (out.back() == '-' || out.back() == '+')) {
            const bool prev_is_word = out.size() >= 2 && std::isalnum((unsigned char)out[out.size() - 2]);
            if (!prev_is_word) {
                negative = (out.back() == '-');
                positive = (out.back() == '+');
                out.pop_back();
            }
        }
        const std::string sign_prefix = negative ? "minus " : (positive ? "plus " : "");

        if (is_percent) {
            words = sign_prefix + words + " percent";
        } else {
            const std::string unit = currency_word(cs, value == 1 && frac_part.empty());
            if (!unit.empty()) {
                if (frac_part.size() == 2 && cs != core_currency::sym::jpy) {
                    const int cents = detail::parse_uint(frac_part, 0, 2);
                    const char* sub = (cs == core_currency::sym::gbp) ? (cents == 1 ? "penny" : "pence")
                                                                      : (cents == 1 ? "cent" : "cents");
                    if (value == 0 && cents > 0) {
                        words = sign_prefix + cardinal(cents) + " " + sub;
                    } else if (cents == 0) {
                        words = sign_prefix + cardinal(value) + " " + currency_word(cs, value == 1);
                    } else {
                        words = sign_prefix + cardinal(value) + " " + currency_word(cs, value == 1) + " and " +
                                cardinal(cents) + " " + sub;
                    }
                } else {
                    words = sign_prefix + words + " " + unit;
                }
            } else {
                words = sign_prefix + words;
            }
        }

        detail::append_word(out, words);

        // Numeric / currency ranges ("15-20", "15–20", "$10-$20", "10-20%").
        if (!is_ordinal) {
            if (const size_t dlen = detail::match_numeric_range(text, start, i); dlen > 0) {
                out += " to";
                i += dlen;
            }
        }
    }
    return out;
}

} // namespace core_num2words_en

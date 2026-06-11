"""Team -> confederation mapping and confederation features.

Covers every team name appearing in data/results.csv. Historical FIFA
entities map to their successor's confederation (Czechoslovakia -> UEFA,
Yemen DPR -> AFC, ...). Teams that changed confederation get their modern
one (Australia -> AFC, Israel/Kazakhstan -> UEFA). Non-FIFA sides
(CONIFA, regions, micronations) map to OTHER unless they are associate
members of a confederation (Zanzibar/Réunion -> CAF, Saint Martin ->
CONCACAF, ...).

The pairwise matchup category (``confed_matchup``) exists because Elo
points are conserved within mostly-closed pools: rating scales drift
apart between confederations, and cross-confederation matches are where
raw Elo differences are least trustworthy (see README).
"""

from __future__ import annotations

import pandas as pd

CONFEDS = ["UEFA", "CONMEBOL", "CONCACAF", "CAF", "AFC", "OFC", "OTHER"]
CONFED_CODE = {c: i for i, c in enumerate(CONFEDS)}

_UEFA = """
Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bulgaria Croatia Cyprus Denmark England Estonia
Finland France Georgia Germany Gibraltar Greece Hungary Iceland Israel Italy Kazakhstan Kosovo Latvia
Liechtenstein Lithuania Luxembourg Malta Moldova Montenegro Netherlands Norway Poland Portugal Romania Russia
Scotland Serbia Slovakia Slovenia Spain Sweden Switzerland Turkey Ukraine Wales
""".split()
_UEFA_MULTI = [
    "Bosnia and Herzegovina", "Czech Republic", "Czechoslovakia", "Faroe Islands", "German DR",
    "North Macedonia", "Northern Ireland", "Republic of Ireland", "San Marino", "Saarland", "Yugoslavia",
]

_CONMEBOL = "Argentina Bolivia Brazil Chile Colombia Ecuador Paraguay Peru Uruguay Venezuela".split()

_CONCACAF = """
Anguilla Aruba Bahamas Barbados Belize Bermuda Bonaire Canada Cuba Curaçao Dominica Grenada Guadeloupe
Guatemala Guyana Haiti Honduras Jamaica Martinique Mexico Montserrat Nicaragua Panama Suriname Greenland
""".split()
_CONCACAF_MULTI = [
    "Antigua and Barbuda", "British Virgin Islands", "Cayman Islands", "Costa Rica", "Dominican Republic",
    "El Salvador", "French Guiana", "Puerto Rico", "Saint Barthélemy", "Saint Kitts and Nevis", "Saint Lucia",
    "Saint Martin", "Saint Pierre and Miquelon", "Saint Vincent and the Grenadines", "Sint Maarten",
    "Trinidad and Tobago", "Turks and Caicos Islands", "United States", "United States Virgin Islands",
]

_CAF = """
Algeria Angola Benin Botswana Burundi Cameroon Chad Comoros Congo Djibouti Egypt Eritrea Eswatini Ethiopia
Gabon Gambia Ghana Guinea Guinea-Bissau Kenya Lesotho Liberia Libya Madagascar Malawi Mali Mauritania
Mauritius Morocco Mozambique Namibia Niger Nigeria Rwanda Senegal Seychelles Somalia Sudan Tanzania Togo
Tunisia Uganda Zambia Zanzibar Zimbabwe Réunion
""".split()
_CAF_MULTI = [
    "Burkina Faso", "Cape Verde", "Central African Republic", "DR Congo", "Equatorial Guinea", "Ivory Coast",
    "Sierra Leone", "South Africa", "South Sudan", "São Tomé and Príncipe", "Western Sahara",
]

_AFC = """
Afghanistan Australia Bahrain Bangladesh Bhutan Brunei Cambodia China Guam India Indonesia Iran Iraq Japan
Jordan Kuwait Kyrgyzstan Laos Lebanon Macau Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Palestine
Philippines Qatar Singapore Syria Taiwan Tajikistan Thailand Timor-Leste Turkmenistan Uzbekistan Vietnam Yemen
""".split()
_AFC_MULTI = [
    "Hong Kong", "North Korea", "North Vietnam", "Northern Mariana Islands", "Saudi Arabia", "South Korea",
    "South Yemen", "Sri Lanka", "United Arab Emirates", "Vietnam Republic", "Yemen DPR",
]

_OFC = """
Fiji Kiribati Micronesia Niue Palau Samoa Tahiti Tonga Tuvalu Vanuatu
""".split()
_OFC_MULTI = [
    "American Samoa", "Cook Islands", "Marshall Islands", "New Caledonia", "New Zealand", "Papua New Guinea",
    "Solomon Islands", "Wallis Islands and Futuna",
]

_OTHER = [
    "Abkhazia", "Alderney", "Ambazonia", "Andalusia", "Arameans Suryoye", "Artsakh", "Asturias", "Aymara",
    "Barawa", "Basque Country", "Biafra", "Brittany", "Canary Islands", "Cascadia", "Catalonia",
    "Central Spain", "Chagos Islands", "Chameria", "Chechnya", "Cilento", "Corsica", "County of Nice",
    "Crimea", "Darfur", "Donetsk PR", "Délvidék", "East Turkestan", "Elba Island", "Ellan Vannin",
    "Falkland Islands", "Felvidék", "Franconia", "Frøya", "Galicia", "Gotland", "Gozo", "Guernsey",
    "Găgăuzia", "Hitra", "Hmong", "Iraqi Kurdistan", "Isle of Man", "Isle of Wight", "Jersey", "Kabylia",
    "Kernow", "Kurdistan", "Kárpátalja", "Luhansk PR", "Madrid", "Manchukuo", "Mapuche", "Matabeleland",
    "Maule Sur", "Mayotte", "Menorca", "Monaco", "Northern Cyprus", "Occitania", "Orkney", "Padania",
    "Panjab", "Parishes of Jersey", "Provence", "Quebec", "Raetia", "Republic of St. Pauli", "Rhodes",
    "Romani people", "Ryūkyū", "Saare County", "Saint Helena", "Sark", "Saugeais", "Sealand", "Seborga",
    "Shetland", "Silesia", "Somaliland", "South Ossetia", "Surrey", "Székely Land", "Sápmi", "Tamil Eelam",
    "Tibet", "Ticino", "Two Sicilies", "United Koreans in Japan", "Vatican City", "West Papua",
    "Western Armenia", "Western Australia", "Western Isles", "Yorkshire", "Yoruba Nation", "Ynys Môn",
    "Åland Islands",
]

CONFEDERATIONS: dict[str, str] = {}
for _names, _conf in [
    (_UEFA + _UEFA_MULTI, "UEFA"),
    (_CONMEBOL, "CONMEBOL"),
    (_CONCACAF + _CONCACAF_MULTI, "CONCACAF"),
    (_CAF + _CAF_MULTI, "CAF"),
    (_AFC + _AFC_MULTI, "AFC"),
    (_OFC + _OFC_MULTI, "OFC"),
    (_OTHER, "OTHER"),
]:
    for _n in _names:
        CONFEDERATIONS[_n] = _conf


def team_confederation(team: str) -> str:
    return CONFEDERATIONS[team]  # KeyError on unknown is intentional


CONFED_FEATURES = ["team_confed", "opp_confed", "confed_matchup"]


def add_confederation_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """Append integer-coded confederation features to a long-format frame."""
    out = long_df.copy()
    team_code = out["team"].map(lambda t: CONFED_CODE[CONFEDERATIONS[t]])
    opp_code = out["opponent"].map(lambda t: CONFED_CODE[CONFEDERATIONS[t]])
    out["team_confed"] = team_code
    out["opp_confed"] = opp_code
    out["confed_matchup"] = team_code * len(CONFEDS) + opp_code
    return out


def is_intercontinental(home_team: pd.Series, away_team: pd.Series) -> pd.Series:
    """True where the two sides belong to different confederations."""
    return home_team.map(CONFEDERATIONS) != away_team.map(CONFEDERATIONS)

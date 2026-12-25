"""Generate the 200-song measured audio catalog.

The old 24 hand-authored, soundless synthetic songs were removed. This script
builds 200 songs with real, deterministic original audio:

* ``s001``-``s100``: 100 original modern electronic/soul/jazz/disco/etc.
  compositions (original titles, artists and algorithmic arrangements).
* ``s101``-``s200``: 100 well-known public-domain compositions (pre-1930,
  composers long deceased), represented by *original synthesized
  arrangements* created by this project. They are not commercial recordings
  and not faithful score transcriptions; they are style-inspired real audio.

Every recipe in ``data/audio_recipes.json`` is synthesized with
:mod:`app.catalog_audio` and then measured with :mod:`app.audio_features`
(Librosa/SciPy/SoundFile). ``data/songs.json`` stores only measured values
from those actual waveforms; no BPM, key or segment energy is fabricated.
Danceability, valence and acousticness are documented heuristic mappings of
measured descriptors (onset strength, spectral centroid, flatness), not human
annotations.

Run from the project root::

    python scripts/generate_sample_data.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.audio_features import SegmentAnalysis, analyze_audio_file  # noqa: E402
from app.catalog_audio import AudioRecipe, synthesize  # noqa: E402
from app.config import SETTINGS  # noqa: E402
from app.metrics import clamp  # noqa: E402
from app.models import CAMELOT_TO_KEY, MusicalKey  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
CATALOG_SR = 22050

LABELS = {
    "l_mod_a": {"name": "Nightglass Audio"},
    "l_mod_b": {"name": "Golden Circuit"},
    "l_mod_c": {"name": "Stillwater Sound"},
    "l_mod_d": {"name": "Blue Meridian"},
    "l_mod_e": {"name": "Prism Harbor Records"},
    "l_mod_f": {"name": "Coastline Editions"},
    "l_pd": {"name": "Public Domain Synthesis"},
}

GENRES = {
    "g_synthpop": {"name": "synthpop"},
    "g_dream_pop": {"name": "dream pop"},
    "g_indie_electronic": {"name": "indie electronic"},
    "g_ambient": {"name": "ambient"},
    "g_neo_soul": {"name": "neo-soul"},
    "g_jazz": {"name": "jazz"},
    "g_funk": {"name": "funk"},
    "g_disco": {"name": "disco"},
    "g_baroque": {"name": "baroque"},
    "g_classical": {"name": "classical"},
    "g_romantic": {"name": "romantic"},
    "g_impressionist": {"name": "impressionist"},
    "g_ragtime": {"name": "ragtime"},
    "g_early_modern": {"name": "early modern"},
}

PRODUCERS = {
    "p_aria": {"name": "Aria Kestrel"},
    "p_milo": {"name": "Milo Fresco"},
    "p_tessa": {"name": "Tessa Lind"},
    "p_ravi": {"name": "Ravi Chandra"},
    "p_elena": {"name": "Elena Voss"},
    "p_juno": {"name": "Juno Park"},
    "p_soren": {"name": "Soren Hale"},
    "p_inez": {"name": "Inez Caldera"},
    "p_synth": {"name": "Music Discovery Graph Synth"},
}

# 25 original modern artists, 4 songs each = 100 original tracks.
MODERN_ARTISTS = [
    ("ar01", "Cassette Aurora", "l_mod_a", "g_dream_pop", "p_aria", ["ar10", "ar16"]),
    ("ar02", "Vector Shore", "l_mod_a", "g_synthpop", "p_milo", ["ar16"]),
    ("ar03", "Halcyon Wire", "l_mod_a", "g_indie_electronic", "p_tessa", []),
    ("ar04", "Solstice Motel", "l_mod_a", "g_dream_pop", "p_aria", []),
    ("ar05", "Saffron Circuit", "l_mod_b", "g_funk", "p_ravi", ["ar08"]),
    ("ar06", "Velvet Telemetry", "l_mod_b", "g_disco", "p_elena", []),
    ("ar07", "Moonlit Arcade", "l_mod_b", "g_synthpop", "p_juno", []),
    ("ar08", "Cinder Club", "l_mod_b", "g_funk", "p_ravi", ["ar05"]),
    ("ar09", "Hollow Meridian", "l_mod_c", "g_ambient", "p_soren", ["ar01", "ar12"]),
    ("ar10", "Linen Coast", "l_mod_c", "g_dream_pop", "p_aria", ["ar01"]),
    ("ar11", "Quiet Polaroid", "l_mod_c", "g_ambient", "p_soren", []),
    ("ar12", "Glasshouse Trio", "l_mod_d", "g_jazz", "p_inez", ["ar09"]),
    ("ar13", "Blue Porcelain", "l_mod_d", "g_neo_soul", "p_tessa", []),
    ("ar14", "Amber Sextet", "l_mod_d", "g_jazz", "p_inez", ["ar16"]),
    ("ar15", "Sable Lantern", "l_mod_d", "g_neo_soul", "p_tessa", []),
    ("ar16", "Neon Kite", "l_mod_e", "g_indie_electronic", "p_juno", ["ar01", "ar14"]),
    ("ar17", "Prism Harbor", "l_mod_e", "g_indie_electronic", "p_elena", []),
    ("ar18", "Silver Undertow", "l_mod_e", "g_dream_pop", "p_aria", []),
    ("ar19", "Low Orbit Club", "l_mod_e", "g_disco", "p_elena", []),
    ("ar20", "Tidal Motel", "l_mod_f", "g_ambient", "p_soren", []),
    ("ar21", "Copper Room", "l_mod_f", "g_neo_soul", "p_tessa", []),
    ("ar22", "Paper Oscillator", "l_mod_f", "g_synthpop", "p_milo", []),
    ("ar23", "Juniper Static", "l_mod_f", "g_indie_electronic", "p_tessa", []),
    ("ar24", "Golden Ferry", "l_mod_f", "g_funk", "p_ravi", []),
    ("ar25", "Northlight Ensemble", "l_mod_d", "g_jazz", "p_inez", []),
]

MODERN_TITLES = [
    "Glass Meridian", "Polaroid Static", "Velvet Circuit", "Harbor Frequencies",
    "Cobalt Weather", "Nightshape", "Paper Satellites", "Silver Undertow",
    "Analog Bloom", "Low Tide Radio", "Echoes in Chlorine", "Concrete Aurora",
    "Half-Light Avenue", "Tangerine Signal", "Driftwood Logic", "Neon Cartography",
    "Sunday Oscillation", "Amber Telemetry", "Suburban Orbit", "Frosted Monitor",
    "Violet Baseline", "Quiet Machinery", "Midnight Overpass", "Soft Architecture",
    "Cassette Sunrise", "Blue Hour Assembly", "Rooftop Telemetry", "Juniper Voltage",
    "Indigo Crossing", "Crystal Interference", "Warm Desaturation", "Glacier Modem",
    "Honeycomb Echo", "Rust & Reverb", "Parallax Dreams", "Marble Static",
    "Velvet Antenna", "Solar Flare Cassette", "Rain on Circuit Board", "Distant Escalator",
    "Lemon Haze Parade", "Northern Frequency", "Silk Overdrive", "Empty Ballroom",
    "Tidal Telemetry", "Copper Sunset", "Winter Spectral", "Golden Interlude",
    "Overhead Wires", "Moss & Magnets", "Paper Lanterns", "Slow Motion City",
    "Electric Meridian", "Hollow Harmonics", "Satin Horizon", "Factory Rain",
    "Pale Constellation", "Ivory Feedback", "Saffron Drift", "Bassline Nocturne",
    "Chrome Meadow", "Lunar Taxi", "Static Carousel", "Autumn Modulation",
    "Glasshouse Rhythm", "Silver Mirage", "Cinder & Velvet", "Loop of Small Lights",
    "Orange Hour", "Broken Metronome", "Coastal Interference", "Mellow Voltage",
    "Faded Stereoscope", "Midnight Aquarium", "Ribbon of Smoke", "Starlit Overpass",
    "Rainbow in Static", "Dusk Compression", "Quiet Satellites", "Amber Veranda",
    "Skyline Lullaby", "Neon Monsoon", "Cotton & Copper", "Vinyl Horizon",
    "Lattice of Air", "Suspended Motion", "Blue Ceramic", "Echo Park Signal",
    "Saffron Circuit", "Foghorn Melody", "Granite Groove", "Soft Collision",
    "Parallel Sunsets", "Night Market Glow", "Tape Hiss Romance", "Porcelain Drift",
    "Chrome & Clover", "Afterhours Frequency", "Soda Fountain Stars", "Low Orbit Lullaby",
]

STYLE_BY_GENRE = {
    "g_synthpop": "electronic",
    "g_dream_pop": "dream_pop",
    "g_indie_electronic": "electronic",
    "g_ambient": "ambient",
    "g_neo_soul": "neo_soul",
    "g_jazz": "jazz",
    "g_funk": "funk_disco",
    "g_disco": "funk_disco",
}

ENERGY_BY_GENRE = {
    "g_synthpop": 0.78,
    "g_dream_pop": 0.62,
    "g_indie_electronic": 0.72,
    "g_ambient": 0.32,
    "g_neo_soul": 0.52,
    "g_jazz": 0.48,
    "g_funk": 0.80,
    "g_disco": 0.86,
}

BPM_BY_GENRE = {
    "g_synthpop": (112, 126),
    "g_dream_pop": (92, 112),
    "g_indie_electronic": (108, 126),
    "g_ambient": (66, 82),
    "g_neo_soul": (82, 96),
    "g_jazz": (84, 108),
    "g_funk": (100, 114),
    "g_disco": (118, 130),
}

CAMELOT_CODES = sorted(CAMELOT_TO_KEY)
MELODIC_CAMELOT = [c for c in CAMELOT_CODES if c.endswith("A")] + [
    c for c in CAMELOT_CODES if c.endswith("B")
]

# 100 well-known public-domain compositions (published before 1930, composers
# deceased long enough for public-domain status in the US and EU). Our audio is
# an original style-inspired synthesized arrangement, never a copyrighted
# recording or a claimed faithful transcription of the score.
PUBLIC_DOMAIN_WORKS = [
    # Johann Sebastian Bach (1685-1750)
    ("Air on the G String", "Johann Sebastian Bach", "g_baroque", 1720, 72, "5A", "classical"),
    ("Brandenburg Concerto No. 3: Allegro", "Johann Sebastian Bach", "g_baroque", 1721, 118, "9B", "classical"),
    ("Cello Suite No. 1: Prelude", "Johann Sebastian Bach", "g_baroque", 1720, 84, "6A", "classical"),
    ("Chorale Prelude: Wachet auf", "Johann Sebastian Bach", "g_baroque", 1731, 76, "5B", "classical"),
    ("Concerto for Two Violins: Allegro", "Johann Sebastian Bach", "g_baroque", 1731, 112, "4A", "classical"),
    ("Fugue in G Minor ('Little')", "Johann Sebastian Bach", "g_baroque", 1708, 104, "8A", "classical"),
    ("Goldberg Variations: Aria", "Johann Sebastian Bach", "g_baroque", 1741, 80, "1B", "classical"),
    ("Invention No. 1 in C Major", "Johann Sebastian Bach", "g_baroque", 1723, 108, "8B", "classical"),
    ("Jesu, Joy of Man's Desiring", "Johann Sebastian Bach", "g_baroque", 1723, 72, "3B", "classical"),
    ("Partita No. 2: Chaconne", "Johann Sebastian Bach", "g_baroque", 1720, 92, "4A", "classical"),
    ("Passacaglia and Fugue in C Minor", "Johann Sebastian Bach", "g_baroque", 1708, 88, "5A", "classical"),
    ("Prelude and Fugue in C Major", "Johann Sebastian Bach", "g_baroque", 1722, 100, "8B", "classical"),
    ("Prelude and Fugue in D Minor", "Johann Sebastian Bach", "g_baroque", 1722, 96, "7A", "classical"),
    ("Siciliano in G Minor", "Johann Sebastian Bach", "g_baroque", 1720, 82, "6A", "classical"),
    ("Suite No. 3 in D Major: Overture", "Johann Sebastian Bach", "g_baroque", 1730, 116, "10B", "classical"),
    ("Toccata and Fugue in D Minor", "Johann Sebastian Bach", "g_baroque", 1704, 112, "7A", "classical"),
    ("Violin Concerto in A Minor: Allegro", "Johann Sebastian Bach", "g_baroque", 1723, 122, "8A", "classical"),
    # Antonio Vivaldi (1678-1741)
    ("The Four Seasons: Spring", "Antonio Vivaldi", "g_baroque", 1725, 128, "10B", "classical"),
    ("The Four Seasons: Summer", "Antonio Vivaldi", "g_baroque", 1725, 132, "5A", "classical"),
    ("The Four Seasons: Autumn", "Antonio Vivaldi", "g_baroque", 1725, 114, "4A", "classical"),
    ("The Four Seasons: Winter", "Antonio Vivaldi", "g_baroque", 1725, 126, "6A", "classical"),
    ("Mandolin Concerto in C Major", "Antonio Vivaldi", "g_baroque", 1725, 120, "8B", "classical"),
    ("Cello Concerto in E Minor", "Antonio Vivaldi", "g_baroque", 1725, 104, "9A", "classical"),
    ("Gloria in D Major", "Antonio Vivaldi", "g_baroque", 1715, 116, "10B", "classical"),
    # George Frideric Handel (1685-1759)
    ("Water Music: Suite No. 1", "George Frideric Handel", "g_baroque", 1717, 108, "7B", "classical"),
    ("Music for the Royal Fireworks: Overture", "George Frideric Handel", "g_baroque", 1749, 100, "8B", "classical"),
    ("Messiah: Hallelujah Chorus", "George Frideric Handel", "g_baroque", 1742, 112, "11B", "classical"),
    ("Concerto Grosso No. 1 in G Major", "George Frideric Handel", "g_baroque", 1739, 104, "9B", "classical"),
    # Johann Pachelbel (1653-1706)
    ("Canon in D Major", "Johann Pachelbel", "g_baroque", 1680, 76, "10B", "classical"),
    # Wolfgang Amadeus Mozart (1756-1791)
    ("Eine kleine Nachtmusik: Allegro", "Wolfgang Amadeus Mozart", "g_classical", 1787, 124, "9B", "classical"),
    ("Symphony No. 40: Molto allegro", "Wolfgang Amadeus Mozart", "g_classical", 1788, 128, "9A", "classical"),
    ("Symphony No. 41 'Jupiter': Allegro", "Wolfgang Amadeus Mozart", "g_classical", 1788, 126, "11B", "classical"),
    ("Piano Concerto No. 21: Andante", "Wolfgang Amadeus Mozart", "g_classical", 1785, 72, "11B", "classical"),
    ("Clarinet Concerto: Adagio", "Wolfgang Amadeus Mozart", "g_classical", 1791, 68, "11B", "classical"),
    ("Requiem: Lacrimosa", "Wolfgang Amadeus Mozart", "g_classical", 1791, 74, "5A", "classical"),
    ("The Magic Flute: Overture", "Wolfgang Amadeus Mozart", "g_classical", 1791, 118, "10B", "classical"),
    ("The Marriage of Figaro: Overture", "Wolfgang Amadeus Mozart", "g_classical", 1786, 128, "12B", "classical"),
    ("Don Giovanni: Overture", "Wolfgang Amadeus Mozart", "g_classical", 1787, 120, "5A", "classical"),
    ("Piano Sonata No. 16: Allegro", "Wolfgang Amadeus Mozart", "g_classical", 1783, 116, "8B", "classical"),
    ("Turkish March (Rondo alla Turca)", "Wolfgang Amadeus Mozart", "g_classical", 1783, 124, "8A", "classical"),
    # Ludwig van Beethoven (1770-1827)
    ("Symphony No. 5: Allegro con brio", "Ludwig van Beethoven", "g_classical", 1808, 124, "5A", "classical"),
    ("Symphony No. 6 'Pastoral': Allegro", "Ludwig van Beethoven", "g_classical", 1808, 112, "9B", "classical"),
    ("Symphony No. 7: Allegretto", "Ludwig van Beethoven", "g_classical", 1812, 104, "7A", "classical"),
    ("Symphony No. 9: Ode to Joy Theme", "Ludwig van Beethoven", "g_classical", 1824, 108, "8B", "classical"),
    ("Moonlight Sonata: Adagio sostenuto", "Ludwig van Beethoven", "g_classical", 1801, 66, "5A", "classical"),
    ("Fur Elise", "Ludwig van Beethoven", "g_classical", 1810, 88, "5A", "classical"),
    ("Violin Concerto: Allegro", "Ludwig van Beethoven", "g_classical", 1806, 116, "11B", "classical"),
    ("Egmont Overture", "Ludwig van Beethoven", "g_classical", 1810, 110, "5A", "classical"),
    # Franz Schubert (1797-1828)
    ("Ave Maria", "Franz Schubert", "g_romantic", 1825, 70, "5A", "classical"),
    ("Symphony No. 8 'Unfinished': Allegro", "Franz Schubert", "g_romantic", 1822, 106, "7A", "classical"),
    ("Impromptu in G-flat Major", "Franz Schubert", "g_romantic", 1827, 84, "10B", "classical"),
    ("Moment Musical No. 3 in F Minor", "Franz Schubert", "g_romantic", 1823, 98, "5A", "classical"),
    ("March Militaire No. 1", "Franz Schubert", "g_romantic", 1818, 118, "10B", "classical"),
    # Frederic Chopin (1810-1849)
    ("Nocturne in E-flat Major, Op. 9 No. 2", "Frederic Chopin", "g_romantic", 1832, 72, "5B", "classical"),
    ("Prelude in E Minor, Op. 28 No. 4", "Frederic Chopin", "g_romantic", 1839, 68, "9A", "classical"),
    ("Waltz in D-flat Major ('Minute')", "Frederic Chopin", "g_romantic", 1847, 132, "8B", "classical"),
    ("Waltz in A Minor, Op. 68 No. 2", "Frederic Chopin", "g_romantic", 1832, 116, "8A", "classical"),
    ("Polonaise in A Major ('Military')", "Frederic Chopin", "g_romantic", 1842, 120, "11B", "classical"),
    ("Etude in E Major, Op. 10 No. 3", "Frederic Chopin", "g_romantic", 1832, 78, "9B", "classical"),
    ("Ballade No. 1 in G Minor", "Frederic Chopin", "g_romantic", 1835, 94, "6A", "classical"),
    # Franz Liszt (1811-1886)
    ("Liebestraume No. 3", "Franz Liszt", "g_romantic", 1850, 72, "11B", "classical"),
    ("Hungarian Rhapsody No. 2", "Franz Liszt", "g_romantic", 1847, 118, "5A", "classical"),
    ("Un sospiro (Etude de concert)", "Franz Liszt", "g_romantic", 1845, 84, "10B", "classical"),
    # Johannes Brahms (1833-1897)
    ("Symphony No. 3: Allegro con brio", "Johannes Brahms", "g_romantic", 1883, 116, "8B", "classical"),
    ("Hungarian Dance No. 5", "Johannes Brahms", "g_romantic", 1869, 126, "5A", "classical"),
    ("Lullaby (Wiegenlied)", "Johannes Brahms", "g_romantic", 1868, 68, "8B", "classical"),
    ("Academic Festival Overture", "Johannes Brahms", "g_romantic", 1880, 112, "5A", "classical"),
    ("Intermezzo in A Major, Op. 118 No. 2", "Johannes Brahms", "g_romantic", 1893, 76, "11B", "classical"),
    # Pyotr Ilyich Tchaikovsky (1840-1893)
    ("Swan Lake: Swan Theme", "Pyotr Ilyich Tchaikovsky", "g_romantic", 1876, 82, "6A", "classical"),
    ("The Nutcracker: Sugar Plum Fairy", "Pyotr Ilyich Tchaikovsky", "g_romantic", 1892, 108, "6A", "classical"),
    ("1812 Overture", "Pyotr Ilyich Tchaikovsky", "g_romantic", 1880, 120, "8B", "classical"),
    ("Romeo and Juliet: Love Theme", "Pyotr Ilyich Tchaikovsky", "g_romantic", 1869, 74, "10B", "classical"),
    ("Symphony No. 6 'Pathetique': Allegro", "Pyotr Ilyich Tchaikovsky", "g_romantic", 1893, 112, "7A", "classical"),
    # Antonin Dvorak (1841-1904)
    ("Symphony No. 9 'New World': Largo", "Antonin Dvorak", "g_romantic", 1893, 70, "10B", "classical"),
    ("Humoresque No. 7", "Antonin Dvorak", "g_romantic", 1894, 96, "8B", "classical"),
    ("Slavonic Dance No. 2", "Antonin Dvorak", "g_romantic", 1878, 124, "7A", "classical"),
    # Edvard Grieg (1843-1907)
    ("Peer Gynt: Morning Mood", "Edvard Grieg", "g_romantic", 1875, 76, "9B", "classical"),
    ("Piano Concerto in A Minor: Allegro", "Edvard Grieg", "g_romantic", 1868, 122, "8A", "classical"),
    ("Norwegian Dance No. 2", "Edvard Grieg", "g_romantic", 1881, 118, "9B", "classical"),
    # Camille Saint-Saens (1835-1921)
    ("Carnival of the Animals: Aquarium", "Camille Saint-Saens", "g_romantic", 1886, 80, "10B", "classical"),
    ("Danse Macabre", "Camille Saint-Saens", "g_romantic", 1874, 122, "5A", "classical"),
    ("Samson and Delilah: Bacchanale", "Camille Saint-Saens", "g_romantic", 1877, 128, "7A", "classical"),
    # Modest Mussorgsky (1839-1881)
    ("Pictures at an Exhibition: Promenade", "Modest Mussorgsky", "g_romantic", 1874, 92, "10B", "classical"),
    # Nikolai Rimsky-Korsakov (1844-1908)
    ("Scheherazade: The Sea and Sinbad", "Nikolai Rimsky-Korsakov", "g_romantic", 1888, 106, "6A", "classical"),
    # Edward Elgar (1857-1934)
    ("Enigma Variations: Nimrod", "Edward Elgar", "g_early_modern", 1899, 68, "8B", "classical"),
    # Gabriel Faure (1845-1924)
    ("Pavane, Op. 50", "Gabriel Faure", "g_impressionist", 1887, 74, "8B", "ambient"),
    # Claude Debussy (1862-1918)
    ("Clair de lune", "Claude Debussy", "g_impressionist", 1890, 68, "10B", "ambient"),
    ("Prelude a l'apres-midi d'un faune", "Claude Debussy", "g_impressionist", 1894, 76, "5A", "ambient"),
    ("Golliwogg's Cakewalk", "Claude Debussy", "g_impressionist", 1908, 116, "7A", "classical"),
    ("Arabesque No. 1", "Claude Debussy", "g_impressionist", 1891, 88, "11B", "ambient"),
    # Maurice Ravel (1875-1937; pre-1930 works)
    ("Pavane pour une infante defunte", "Maurice Ravel", "g_impressionist", 1899, 70, "5B", "ambient"),
    ("Bolero", "Maurice Ravel", "g_impressionist", 1928, 92, "8A", "classical"),
    ("Ma Mere l'Oye: Pavane", "Maurice Ravel", "g_impressionist", 1910, 78, "10B", "classical"),
    # Erik Satie (1866-1925)
    ("Gymnopedie No. 1", "Erik Satie", "g_impressionist", 1888, 68, "5A", "ambient"),
    ("Gnossienne No. 1", "Erik Satie", "g_impressionist", 1890, 72, "9A", "ambient"),
    # Isaac Albeniz (1860-1909), Enrique Granados (1867-1916)
    ("Asturias (Leyenda)", "Isaac Albeniz", "g_early_modern", 1892, 108, "7A", "classical"),
    ("Spanish Dance No. 5", "Enrique Granados", "g_early_modern", 1900, 118, "5A", "classical"),
    # Gustav Holst (1874-1934)
    ("The Planets: Mars, the Bringer of War", "Gustav Holst", "g_early_modern", 1918, 112, "5A", "classical"),
    # Scott Joplin (1868-1917)
    ("Maple Leaf Rag", "Scott Joplin", "g_ragtime", 1899, 104, "8B", "ragtime"),
    ("The Entertainer", "Scott Joplin", "g_ragtime", 1902, 98, "10B", "ragtime"),
]

CLASSICAL_ALBUMS = {
    "g_baroque": ("Baroque Original Synthesis", 2026),
    "g_classical": ("Classical Era Original Synthesis", 2026),
    "g_romantic": ("Romantic Original Synthesis", 2026),
    "g_impressionist": ("Impressionist Original Synthesis", 2026),
    "g_ragtime": ("Ragtime Original Synthesis", 2026),
    "g_early_modern": ("Early Modern Original Synthesis", 2026),
}


def _instruments_for_style(style: str) -> list[str]:
    return {
        "electronic": ["synthesized kick", "synth bass", "analog pad", "plucked synth lead", "hi-hat"],
        "dream_pop": ["warm synth pad", "bell arpeggio", "soft kick", "sub bass", "brushed hat"],
        "neo_soul": ["electric-piano synthesis", "warm bass", "brush snare", "bell lead", "hi-hat"],
        "jazz": ["walking bass synth", "comping piano synth", "brush snare", "plucked lead", "ride hat"],
        "ambient": ["bowed string pad", "soft low pulse", "sparse bell melody"],
        "funk_disco": ["four-on-the-floor kick", "slap synth bass", "chord stabs", "bright pluck lead", "hi-hat"],
        "classical": ["piano synthesis", "bowed string pad", "soft timpani pulse", "arpeggio melody"],
        "ragtime": ["stride bass synth", "ragtime piano synthesis", "brush snare", "hi-hat"],
    }[style]


def _segment_features(
    segment: SegmentAnalysis, instruments: list[str], fallback_bpm: float
) -> dict:
    """Map measured descriptors onto the catalog feature schema.

    Short intro/outro slices occasionally yield fewer than three local beats;
    those use the track-level measured BPM from the same waveform.
    """

    energy = clamp(segment.rms_energy or 0.0, 0.0, 1.0)
    beat_conf = segment.beat_confidence or 0.0
    onset = segment.onset_strength or 0.0
    danceability = clamp(0.55 * beat_conf + 0.45 * clamp(onset * 4.0, 0.0, 1.0), 0.0, 1.0)
    centroid = segment.spectral_centroid_hz or 1200.0
    from app.audio_features import estimate_key_from_chroma

    camelot, _ = estimate_key_from_chroma(segment.chroma_mean)
    key = None
    if camelot is not None:
        tonic, mode = CAMELOT_TO_KEY[camelot]
        key = {"tonic": tonic, "mode": mode, "camelot": camelot}
    valence = clamp(
        0.20 + 0.40 * (centroid / 4000.0) + (0.18 if key and key["mode"] == "major" else 0.0),
        0.0,
        1.0,
    )
    flatness = segment.spectral_flatness or 0.20
    acousticness = clamp(
        0.25 + 0.45 * (1.0 - min(1.0, onset * 5.0)) + 0.25 * flatness,
        0.0,
        1.0,
    )
    return {
        "bpm": segment.bpm if segment.bpm is not None else fallback_bpm,
        "energy": round(energy, 4),
        "danceability": round(danceability, 4),
        "valence": round(valence, 4),
        "acousticness": round(acousticness, 4),
        "instrumentalness": 1.0,
        "key": key,
        "instruments": instruments,
        "embedding": None,
    }


def _song_features(analysis, instruments: list[str]) -> dict:
    track_bpm = analysis.bpm or 100.0
    segments = [
        _segment_features(seg, instruments, track_bpm)
        for seg in analysis.segments.values()
    ]
    avg = lambda key: round(sum(float(s[key] or 0.0) for s in segments) / len(segments), 4)
    key = None
    if analysis.key_camelot is not None:
        tonic, mode = CAMELOT_TO_KEY[analysis.key_camelot]
        key = {"tonic": tonic, "mode": mode, "camelot": analysis.key_camelot}
    return {
        "bpm": analysis.bpm,
        "energy": avg("energy"),
        "danceability": avg("danceability"),
        "valence": avg("valence"),
        "acousticness": avg("acousticness"),
        "instrumentalness": 1.0,
        "key": key,
        "instruments": instruments,
        "embedding": None,
    }


def main() -> None:
    catalog: dict = {"genres": GENRES, "producers": PRODUCERS, "labels": LABELS, "artists": {}, "albums": {}}
    songs: list[dict] = []
    recipes: dict[str, dict] = {}

    # Original modern artists and albums.
    for artist_id, name, label_id, genre_id, producer_id, collaborators in MODERN_ARTISTS:
        catalog["artists"][artist_id] = {
            "name": name,
            "label_id": label_id,
            "collaborator_ids": collaborators,
        }
        catalog["albums"][f"al_{artist_id}"] = {
            "title": f"{name} — Sessions",
            "artist_id": artist_id,
            "year": 2025 + (int(artist_id[2:]) % 2),
        }
        # Symmetric collaboration links.
        for other_id in collaborators:
            other = catalog["artists"].get(other_id)
            if other is not None and artist_id not in other["collaborator_ids"]:
                other["collaborator_ids"].append(artist_id)

    # Public-domain composers and one original-synthesis album per composer.
    pd_composers = sorted({work[1] for work in PUBLIC_DOMAIN_WORKS})
    composer_ids = {name: f"cpd{index:03d}" for index, name in enumerate(pd_composers, start=1)}
    for name, artist_id in composer_ids.items():
        catalog["artists"][artist_id] = {
            "name": name,
            "label_id": "l_pd",
            "collaborator_ids": [],
        }
        first_work = next(work for work in PUBLIC_DOMAIN_WORKS if work[1] == name)
        catalog["albums"][f"al_{artist_id}"] = {
            "title": f"{CLASSICAL_ALBUMS[first_work[2]][0]} — {name}",
            "artist_id": artist_id,
            "year": 2026,
        }

    # Build all 200 song specs first, then synthesize and measure them.
    specs: list[dict] = []
    for index in range(100):
        artist_idx = index // 4
        artist_id, _, label_id, genre_id, producer_id, _ = MODERN_ARTISTS[artist_idx]
        bpm_lo, bpm_hi = BPM_BY_GENRE[genre_id]
        bpm = round(bpm_lo + ((index * 17) % 13) / 12.0 * (bpm_hi - bpm_lo), 1)
        camelot = CAMELOT_CODES[(index * 5 + 3) % len(CAMELOT_CODES)]
        energy = ENERGY_BY_GENRE[genre_id]
        specs.append(
            {
                "song_id": f"s{index + 1:03d}",
                "title": MODERN_TITLES[index],
                "artist_id": artist_id,
                "album_id": f"al_{artist_id}",
                "genre_ids": [genre_id],
                "producer_ids": [producer_id],
                "label_id": label_id,
                "source": "generated",
                "recipe": AudioRecipe(
                    bpm=bpm,
                    camelot=camelot,
                    style=STYLE_BY_GENRE[genre_id],
                    seed=10_000 + index * 37,
                    energy=energy,
                    intro_level=0.38 + (index % 5) * 0.04,
                    outro_level=0.62 + (index % 4) * 0.08,
                    duration_sec=14.0,
                    title=MODERN_TITLES[index],
                ),
            }
        )

    for offset, (title, composer, genre_id, _year, bpm, camelot, style) in enumerate(PUBLIC_DOMAIN_WORKS):
        index = 100 + offset
        specs.append(
            {
                "song_id": f"s{index + 1:03d}",
                "title": title,
                "artist_id": composer_ids[composer],
                "album_id": f"al_{composer_ids[composer]}",
                "genre_ids": [genre_id],
                "producer_ids": ["p_synth"],
                "label_id": "l_pd",
                "source": "public_domain",
                "recipe": AudioRecipe(
                    bpm=float(bpm),
                    camelot=camelot,
                    style=style,
                    seed=30_000 + index * 41,
                    energy=0.60 + (index % 5) * 0.05,
                    intro_level=0.35 + (index % 4) * 0.05,
                    outro_level=0.60 + (index % 5) * 0.07,
                    duration_sec=14.0,
                    title=title,
                ),
            }
        )

    assert len(specs) == 200, len(specs)
    with tempfile.TemporaryDirectory(prefix="mdg_catalog_") as tmp:
        wav_path = Path(tmp) / "track.wav"
        for spec in specs:
            recipe = spec["recipe"]
            waveform = synthesize(recipe)
            import soundfile as sf

            sf.write(str(wav_path), waveform.astype("float32"), CATALOG_SR, subtype="PCM_16")
            analysis = analyze_audio_file(wav_path, spec["song_id"])
            instruments = _instruments_for_style(recipe.style)
            features = _song_features(analysis, instruments)
            segments = {
                name: _segment_features(segment, instruments, analysis.bpm)
                for name, segment in analysis.segments.items()
            }
            if features["bpm"] is None:
                raise RuntimeError(f"Could not measure BPM for {spec['song_id']} ({spec['title']})")
            if features["key"] is None:
                raise RuntimeError(f"Could not measure key for {spec['song_id']} ({spec['title']})")
            songs.append(
                {
                    "song_id": spec["song_id"],
                    "title": spec["title"],
                    "artist_id": spec["artist_id"],
                    "album_id": spec["album_id"],
                    "genre_ids": spec["genre_ids"],
                    "producer_ids": spec["producer_ids"],
                    "label_id": spec["label_id"],
                    "duration_sec": int(round(recipe.duration_sec)),
                    "features": features,
                    "segments": segments,
                    "source": spec["source"],
                }
            )
            recipes[spec["song_id"]] = recipe.to_dict()
            if len(songs) % 25 == 0:
                print(f"measured {len(songs)}/200", flush=True)

    (DATA_DIR / "catalog.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "songs.json").write_text(
        json.dumps(songs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "audio_recipes.json").write_text(
        json.dumps(recipes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("Wrote 200 measured songs, catalog entities and audio recipes.")


if __name__ == "__main__":
    main()

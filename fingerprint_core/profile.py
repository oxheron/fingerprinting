"""The database/query profile shared by builders and recognizers."""

AUDFPRINT_SAMPLERATE = 11025
AUDFPRINT_DENSITY = 70.0
AUDFPRINT_FANOUT = 8
AUDFPRINT_HASHBITS = 20
AUDFPRINT_BUCKETSIZE = 256
AUDFPRINT_MAXTIMEBITS = 17
AUDFPRINT_DB_SHIFTS = 0
AUDFPRINT_QUERY_SHIFTS = 4


def audfprint_params():
    """Return metadata persisted with a compatible fingerprint database."""
    from .filtering import FINGERPRINT_FILTER_PROFILE

    return {
        "samplerate": AUDFPRINT_SAMPLERATE,
        "density": AUDFPRINT_DENSITY,
        "fanout": AUDFPRINT_FANOUT,
        "hashbits": AUDFPRINT_HASHBITS,
        "bucketsize": AUDFPRINT_BUCKETSIZE,
        "maxtimebits": AUDFPRINT_MAXTIMEBITS,
        "db_shifts": AUDFPRINT_DB_SHIFTS,
        "query_shifts": AUDFPRINT_QUERY_SHIFTS,
        "filter_profile": FINGERPRINT_FILTER_PROFILE,
    }

import pytest

from scripts.fetch_reference_splits import verify


def test_wrong_reference_hash_is_rejected():
    with pytest.raises(ValueError, match='Intégrité'):
        verify('train', b'fake.wav|hi\n')

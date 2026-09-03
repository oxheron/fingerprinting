"""Small safety extensions around the pinned audfprint hash table."""

import numpy as np

from .audfprint_runtime import hash_table


class ManagedHashTable(hash_table.HashTable):
    """Audfprint table with bounded IDs and memory-safe track replacement."""

    def __setstate__(self, state):
        """Accept regular and slots-style states from compatible pickles."""
        if isinstance(state, tuple) and len(state) == 2:
            dict_state, slot_state = state
            if dict_state:
                self.__dict__.update(dict_state)
            if slot_state:
                self.__dict__.update(slot_state)
        else:
            self.__dict__.update(state)

    def name_to_id(self, name, add_if_missing=False):
        if (isinstance(name, (str, bytes)) and name not in self.names and
                add_if_missing and None not in self.names):
            max_tracks = (1 << (32 - self.maxtimebits)) - 1
            if len(self.names) >= max_tracks:
                raise ValueError(
                    f"audfprint database is full ({max_tracks} tracks with "
                    f"maxtimebits={self.maxtimebits})")
        track_id = super().name_to_id(name, add_if_missing=add_if_missing)
        self.hashesperid = self.hashesperid.astype(np.uint32, copy=False)
        return track_id

    def remove(self, name):
        """Remove a track without allocating a mask the size of the table."""
        track_id = self.name_to_id(name)
        encoded_id = track_id + 1
        chunk_rows = 4096
        for start in range(0, len(self.counts), chunk_rows):
            stop = min(start + chunk_rows, len(self.counts))
            id_mask = ((self.table[start:stop] >> self.maxtimebits)
                       == encoded_id)
            for local_row in np.nonzero(np.any(id_mask, axis=1))[0]:
                hash_value = start + int(local_row)
                stored = min(self.depth, int(self.counts[hash_value]))
                values = self.table[hash_value, :stored]
                remaining = values[
                    (values >> self.maxtimebits) != encoded_id]
                self.table[hash_value, :] = 0
                self.table[hash_value, :len(remaining)] = remaining
                # Overfull buckets have already dropped entries, so only the
                # exact number still stored can be retained after removal.
                self.counts[hash_value] = len(remaining)
        self.names[track_id] = None
        self.hashesperid[track_id] = 0
        self.dirty = True

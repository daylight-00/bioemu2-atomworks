"""Bind chain-keyed raw A3M to the canonical native chain IDs."""

from collections.abc import Mapping
from io import StringIO

from Bio import SeqIO
from bioemu2 import MSA, Protein


def bind_msa(system, identity, msa: MSA | Mapping[str, str] | None):
    """None explicitly selects query-only features, with no remote MSA lookup."""
    sequences = {
        c: e.sequence
        for e in system.entities
        if isinstance(e, Protein)
        for c in e.asym_ids
    }
    if msa is None:
        return MSA({c: f">query\n{s}\n" for c, s in sequences.items()})
    if not isinstance(msa, MSA):
        msa = MSA(msa)

    def convert(rows, paired):
        ids = identity.native_ids
        expected = {k for k, v in ids.items() if v in sequences}
        if set(rows) != expected:
            raise ValueError(
                f"MSA chain keys must be {sorted(expected)}, got {sorted(rows)}"
            )
        counts = set()
        for key, text in rows.items():
            seq = sequences[ids[key]]
            records = list(SeqIO.parse(StringIO(text), "fasta"))
            if not records or str(records[0].seq) != seq:
                raise ValueError(f"MSA query mismatch for {key}")
            counts.add(len(records))
            for rec in records:
                if sum(not x.islower() and x != "." for x in str(rec.seq)) != len(seq):
                    raise ValueError(f"MSA width mismatch for {key}")
        if paired and (len(counts) != 1 or len(set(sequences.values())) < 2):
            raise ValueError("Paired MSA requires a heteromer and aligned row counts")
        return {ids[k]: v for k, v in rows.items()}

    return MSA(
        convert(msa.unpaired_a3m, False),
        None if msa.paired_a3m is None else convert(msa.paired_a3m, True),
    )

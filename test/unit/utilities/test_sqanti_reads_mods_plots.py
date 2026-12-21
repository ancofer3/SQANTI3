import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

main_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, main_path)

from src.utilities import sqanti_reads_mods_plots as mods_plots
from src.utilities.sqanti_reads_mods_plots import (
    add_ujc_positions, plot_dist_3p, plot_metagene, plot_sample_correlation, run_mods_plots,
    sites_in_all_samples
)


def reads_table(rows):
    return pd.DataFrame(rows, columns=["sampleID", "isoform", "read_start", "read_end", "strand",
                                       "jxn_string", "jxnHash"])


def sites_table(rows):
    return pd.DataFrame(rows, columns=["sampleID", "jxnHash", "mod_type", "mod_pos"])


class TestAddUjcPositions:
    """Test suite for add_ujc_positions."""

    def test_multiexon_site_position(self):
        """Exons 1000-1099 and 2000-2099 on the + strand: position 2009 is 110 nt into the UJC."""
        reads = reads_table([["s1", "r1", 1000, 2099, "+", "chr1_+_1100_1999", "h1"]])
        sites = sites_table([["s1", "h1", "m6A", 2009]])
        placed, _, _ = add_ujc_positions(sites, reads)
        assert placed["ujc_length"].tolist() == [200]
        assert placed["tx_pos"].tolist() == [109]
        assert placed["dist_3p"].tolist() == [90]
        assert placed["dist_junction"].tolist() == [10]

    @pytest.mark.xfail(reason="PR #646 issue 1, pending: monoexon reads of a UJC should be grouped by overlap; "
                              "meanwhile the metagene and the distance to the 3' end leave monoexon UJCs out")
    def test_monoexon_reads_of_different_exons_share_a_hash(self):
        """Monoexon reads assigned to a reference transcript are named after the transcript, so
        fragments in different exons share a UJC. A site must not be placed on an exon that spans
        the intron between them."""
        jxn = "chr1_+_monoexon_ENST0001_incomplete-splice_match"
        reads = reads_table([["s1", "r1", 1000, 1999, "+", jxn, "h1"],
                             ["s1", "r2", 201000, 201999, "+", jxn, "h1"]])
        sites = sites_table([["s1", "h1", "m6A", 1500]])
        placed, _, _ = add_ujc_positions(sites, reads)
        # 1000 nt is the longest read; a larger model means the two fragments were joined
        assert placed["ujc_length"].iloc[0] <= 1000
        assert placed["dist_3p"].iloc[0] <= 499


class TestMonoexonLeftOut:
    """Until monoexon reads are grouped by overlap (issue 1 of the review of PR #646), the metagene and the
    distance to the 3' end leave monoexon UJCs out, and so does the read coverage of the metagene."""

    MULTIEXON = "chr1_+_1100_1999"
    MONOEXON = "chr1_+_monoexon_ENST0002_full-splice_match"

    def test_monoexon_reads_are_not_part_of_the_coverage(self):
        """The multiexon read covers its whole UJC. The second monoexon read covers half of its UJC, so it
        would lower the second half of the coverage if monoexon reads were counted."""
        reads = reads_table([["s1", "r1", 1000, 2099, "+", self.MULTIEXON, "h1"],
                             ["s1", "r2", 5000, 5999, "+", self.MONOEXON, "h2"],
                             ["s1", "r3", 5000, 5499, "+", self.MONOEXON, "h2"]])
        sites = sites_table([["s1", "h1", "m6A", 2009]])
        _, coverage, _ = add_ujc_positions(sites, reads)
        assert coverage["read_fraction"].tolist() == pytest.approx([1.0] * len(coverage))

    def test_monoexon_sites_still_get_a_position(self):
        """The sites of monoexon UJCs keep their columns: only the two plots leave them out."""
        reads = reads_table([["s1", "r1", 5000, 5999, "+", self.MONOEXON, "h2"]])
        sites = sites_table([["s1", "h2", "m6A", 5499]])
        placed, _, _ = add_ujc_positions(sites, reads)
        assert placed[["tx_pos", "ujc_length", "dist_3p"]].values.tolist() == [[499, 1000, 500]]

    @staticmethod
    def placed_sites():
        """A site of a multiexon UJC near the 5' end and one of a monoexon UJC near the 3' end."""
        return pd.DataFrame([["s1", "m6A", 2, 10.0, 950, 20, 10, 0.5],
                             ["s1", "m6A", 1, 90.0, 50, 20, 10, 0.5]],
                            columns=["sampleID", "mod_type", "exons", "rel_pos", "dist_3p",
                                     "n_cov", "n_mod", "occupancy"])

    @staticmethod
    def data_points(ax):
        """x values of the lines with data of an axis (legend handles have none)."""
        return sorted(x for line in ax.lines for x in line.get_xdata())

    @pytest.mark.parametrize("multiexon_only, n_points", [(False, 2), (True, 1)])
    def test_metagene(self, multiexon_only, n_points):
        coverage = pd.DataFrame({"sampleID": "s1", "rel_pos": [25.0, 75.0], "read_fraction": [1.0, 1.0]})
        fig = plot_metagene(self.placed_sites(), coverage, ["m6A"], min_cov=1, multiexon_only=multiexon_only)
        try:
            # First row: share of the sites of the type in each bin, a point per bin with sites
            assert len(self.data_points(fig.axes[0])) == n_points
            assert fig._suptitle.get_text().endswith("(multiexonic UJCs)") == multiexon_only
        finally:
            plt.close(fig)

    @pytest.mark.parametrize("multiexon_only, n_points", [(False, 2), (True, 1)])
    def test_dist_3p(self, multiexon_only, n_points):
        fig = plot_dist_3p(self.placed_sites(), ["m6A"], min_cov=1, multiexon_only=multiexon_only)
        try:
            # First row: number of sites in each bin of distance to the 3' end
            assert len(self.data_points(fig.axes[0])) == n_points
            assert fig._suptitle.get_text().endswith("(multiexonic UJCs)") == multiexon_only
        finally:
            plt.close(fig)


def coverage_reads(rows):
    """Reads with the columns sites_in_all_samples needs: sampleID, isoform, read_start, read_end, jxnHash."""
    return pd.DataFrame(rows, columns=["sampleID", "isoform", "read_start", "read_end", "jxnHash"])


def modified_sites(rows):
    """Rows of the sites tables of several samples: sampleID, jxnHash, mod_type, mod_pos, n_mod."""
    return pd.DataFrame(rows, columns=["sampleID", "jxnHash", "mod_type", "mod_pos", "n_mod"])


class TestSitesInAllSamples:
    """Test suite for sites_in_all_samples (issue 2 of the review of PR #646)."""

    def test_covered_unmodified_site_gets_occupancy_zero(self):
        """Position 1500 of h1 is modified in one read of s1. s2 covers it with two reads, none modified,
        so it has no row in its sites table: it must count as occupancy 0, not be left out."""
        reads = coverage_reads([["s1", "r1", 1000, 1999, "h1"], ["s1", "r2", 1000, 1999, "h1"],
                                ["s2", "r3", 1000, 1999, "h1"], ["s2", "r4", 1200, 1800, "h1"]])
        sites = modified_sites([["s1", "h1", "m6A", 1500, 1]])
        full = sites_in_all_samples(sites, reads).set_index("sampleID")
        assert full.loc["s1", ["n_mod", "n_cov", "occupancy"]].tolist() == [1, 2, 0.5]
        assert full.loc["s2", ["n_mod", "n_cov", "occupancy"]].tolist() == [0, 2, 0.0]

    def test_reads_ending_before_or_starting_after_the_site_do_not_cover_it(self):
        """Read ends are inclusive: r1 ends at 1500 and covers it, r2 ends at 1499 and r3 starts at 1501."""
        reads = coverage_reads([["s1", "r1", 1000, 1500, "h1"], ["s1", "r2", 1000, 1499, "h1"],
                                ["s1", "r3", 1501, 1999, "h1"]])
        sites = modified_sites([["s1", "h1", "m6A", 1500, 1]])
        assert sites_in_all_samples(sites, reads)["n_cov"].tolist() == [1]

    def test_site_not_covered_in_a_sample_has_no_occupancy(self):
        """s2 has no reads of h1: n_cov 0 and occupancy NaN, so the site is left out of the correlation."""
        reads = coverage_reads([["s1", "r1", 1000, 1999, "h1"], ["s2", "r2", 5000, 5999, "h2"]])
        sites = modified_sites([["s1", "h1", "m6A", 1500, 1]])
        s2 = sites_in_all_samples(sites, reads).set_index("sampleID").loc["s2"]
        assert s2["n_cov"] == 0
        assert pd.isna(s2["occupancy"])

    def test_each_type_is_counted_separately(self):
        """m6A and m5C at the same position: a modified read of one type is not counted for the other."""
        reads = coverage_reads([["s1", "r1", 1000, 1999, "h1"], ["s2", "r2", 1000, 1999, "h1"]])
        sites = modified_sites([["s1", "h1", "m6A", 1500, 1], ["s2", "h1", "m5C", 1500, 1]])
        full = sites_in_all_samples(sites, reads).set_index(["sampleID", "mod_type"])
        assert full.loc[("s1", "m6A"), "n_mod"] == 1
        assert full.loc[("s1", "m5C"), "n_mod"] == 0
        assert full.loc[("s2", "m6A"), "n_mod"] == 0
        assert full.loc[("s2", "m5C"), "n_mod"] == 1


class TestPlotSampleCorrelation:
    """Test suite for plot_sample_correlation."""

    @staticmethod
    def two_reads_per_sample(samples):
        return coverage_reads([[s, f"{s}_r{i}", 1000, 1999, "h1"] for s in samples for i in (1, 2)])

    def test_site_modified_in_one_sample_only_is_used(self):
        """Position 1300 is only modified in s2: with occupancy 0 in s1 it is one of the three sites."""
        reads = self.two_reads_per_sample(["s1", "s2"])
        # Both reads of each sample cover every site
        sites = modified_sites([["s1", "h1", "m6A", 1100, 1], ["s1", "h1", "m6A", 1200, 2],
                                ["s2", "h1", "m6A", 1100, 2], ["s2", "h1", "m6A", 1200, 1],
                                ["s2", "h1", "m6A", 1300, 2]]).assign(n_cov=2)
        fig = plot_sample_correlation(sites, reads, ["m6A"], min_cov=1)
        try:
            assert fig is not None
            assert fig.axes[0].get_title() == "m6A (3 sites)"
        finally:
            plt.close(fig)

    def test_sample_without_modified_sites_is_kept(self):
        """s2 covers the sites of s1 but has no modification: it is a sample with occupancy 0 everywhere,
        so the correlation is still drawn and s2 is in the heatmap."""
        reads = self.two_reads_per_sample(["s1", "s2"])
        sites = modified_sites([["s1", "h1", "m6A", 1100, 1], ["s1", "h1", "m6A", 1200, 2]]).assign(n_cov=2)
        fig = plot_sample_correlation(sites, reads, ["m6A"], min_cov=1)
        try:
            assert fig is not None
            assert [label.get_text() for label in fig.axes[0].get_xticklabels()] == ["s1", "s2"]
        finally:
            plt.close(fig)

    def test_one_sample(self):
        reads = self.two_reads_per_sample(["s1"])
        sites = modified_sites([["s1", "h1", "m6A", 1100, 1]]).assign(n_cov=2)
        assert plot_sample_correlation(sites, reads, ["m6A"], min_cov=1) is None


class TestRunModsPlots:
    """Test suite for run_mods_plots."""

    def test_no_sample_with_reads(self, tmp_path, caplog):
        """With every sample empty there is nothing to draw: one warning and no report."""
        classif = tmp_path / "s1_reads_mods_classification.txt"
        sites = tmp_path / "s1_ujc_mod_sites.tsv"
        classif.write_text("\t".join(mods_plots.READ_COLS + ["m6A_n_mod"]) + "\n")
        sites.write_text("jxnHash\tchrom\tstrand\tmod_type\tmod_pos\tn_mod\tmean_prob\tn_reads_ujc\tn_cov\toccupancy\n")
        design = tmp_path / "design.csv"
        design.write_text(f"sampleID,mod_classification_file,ujc_mod_sites_file\ns1,{classif},{sites}\n")
        mods_plots.reads_logger.addHandler(caplog.handler)
        try:
            result = run_mods_plots(str(design), str(tmp_path), "test", SimpleNamespace(MODTYPES=["m6A"]))
        finally:
            mods_plots.reads_logger.removeHandler(caplog.handler)
        assert result is None
        assert "the modification plots are skipped" in caplog.text
        assert not (tmp_path / "test_mods_plots.pdf").exists()

import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point
from sklearn.cluster import DBSCAN
from geopandas.testing import assert_geodataframe_equal, assert_geoseries_equal

import trackintel as ti
from trackintel.geogr.distances import calculate_distance_matrix


@pytest.fixture
def example_staypoints():
    """Staypoints for location generation.
    Staypoints have non-continous ids and should result in noise and several locations per user.

    With epsilon=10, num_samples=2:

    The following staypoint ids should form a location (1, 15), (5,6), (80, 3)
    The following staypoint ids should be noise (2, 7)

    for agg_level="dataset"
    The following staypoint ids should form a location (1, 15), (5, 6, 80, 3),
    The following staypoint ids should be noise (2, 7)
    """
    p1 = Point(8.5067847, 47.4)
    p2 = Point(8.5067847, 47.5)
    p3 = Point(8.5067847, 47.6)
    p4 = Point(8.5067847, 47.7)

    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")
    t4 = pd.Timestamp("1971-01-02 08:00:00", tz="utc")
    t5 = pd.Timestamp("1971-01-02 09:00:00", tz="utc")
    t6 = pd.Timestamp("1971-01-02 10:00:00", tz="utc")

    list_dict = [
        {"id": 1, "user_id": 0, "started_at": t1, "finished_at": t2, "geom": p1},
        {"id": 5, "user_id": 0, "started_at": t2, "finished_at": t3, "geom": p2},
        {"id": 2, "user_id": 0, "started_at": t3, "finished_at": t4, "geom": p3},
        {"id": 6, "user_id": 0, "started_at": t4, "finished_at": t5, "geom": p2},
        {"id": 15, "user_id": 0, "started_at": t5, "finished_at": t6, "geom": p1},
        {"id": 7, "user_id": 1, "started_at": t3, "finished_at": t4, "geom": p4},
        {"id": 80, "user_id": 1, "started_at": t4, "finished_at": t5, "geom": p2},
        {"id": 3, "user_id": 1, "started_at": t5, "finished_at": t6, "geom": p2},
    ]
    sp = gpd.GeoDataFrame(data=list_dict, geometry="geom", crs="EPSG:4326")
    sp = sp.set_index("id")
    return ti.Staypoints(sp)


@pytest.fixture
def example_staypoints_merge():
    """
    Staypoints for merge operation

    The following staypoints should be merged: id 2,6,15 for user 0 and 7, 80 for user 1
    Note: id 5 and 2 should not be merged because of time gap
    It must be ensured that 15 and 7 are not merged (different user)
    """
    p1 = Point(8.5067847, 47.4)

    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-02 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 06:45:00", tz="utc")
    t4 = pd.Timestamp("1971-01-02 08:55:00", tz="utc")
    t45 = pd.Timestamp("1971-01-02 08:57:00", tz="utc")
    t5 = pd.Timestamp("1971-01-02 09:00:00", tz="utc")
    t6 = pd.Timestamp("1971-01-02 09:20:00", tz="utc")

    list_dict = [
        {"id": 1, "user_id": 0, "started_at": t1, "finished_at": t2, "geom": p1, "location_id": 1},
        {"id": 5, "user_id": 0, "started_at": t2, "finished_at": t2, "geom": p1, "location_id": 2},
        {"id": 2, "user_id": 0, "started_at": t3, "finished_at": t4, "geom": p1, "location_id": 2},
        {"id": 6, "user_id": 0, "started_at": t4, "finished_at": t45, "geom": p1, "location_id": 2},
        {"id": 15, "user_id": 0, "started_at": t5, "finished_at": t6, "geom": p1, "location_id": 2},
        {"id": 7, "user_id": 1, "started_at": t3, "finished_at": t4, "geom": p1, "location_id": 2},
        {"id": 80, "user_id": 1, "started_at": t45, "finished_at": t5, "geom": p1, "location_id": 2},
        {"id": 3, "user_id": 1, "started_at": t5, "finished_at": t6, "geom": p1, "location_id": 4},
    ]
    sp = gpd.GeoDataFrame(data=list_dict, geometry="geom", crs="EPSG:4326")
    sp = sp.set_index("id")

    # generate empty triplegs for the merge function
    tpls = pd.DataFrame([], columns=["user_id", "started_at", "finished_at"])
    return ti.Staypoints(sp), tpls


@pytest.fixture
def example_triplegs_merge(example_staypoints_merge):
    """Example triplegs for merge operation
    If tripleg is between two staypoint, we don't merge those staypoints
    See staypoints example data above --> tripleg between 5 and 2 and between 6 and 15
    """
    # get staypoints from above
    sp, _ = example_staypoints_merge
    # create triplegs inbetween
    # tripleg between 5 and 2
    t21 = pd.Timestamp("1971-01-02 05:10:00", tz="utc")
    t22 = pd.Timestamp("1971-01-02 05:40:00", tz="utc")
    # tripleg between 6 and 15
    t45 = pd.Timestamp("1971-01-02 08:57:00", tz="utc")
    t5 = pd.Timestamp("1971-01-02 09:00:00", tz="utc")
    list_dict = [
        {"id": 0, "user_id": 0, "started_at": t45, "finished_at": t5},
        {"id": 1, "user_id": 0, "started_at": t21, "finished_at": t22},
    ]
    # geometry is not required for the merge operation, so we leave it away
    tpls = pd.DataFrame(data=list_dict)
    tpls = tpls.set_index("id")
    return sp, tpls


class TestGenerate_locations:
    """Tests for generate_locations() method."""

    def test_empty_generation(self, example_staypoints):
        """The function should run without error if the generation result is empty (no locations could be generated)."""
        # the pfs would not generate staypoints with the default parameters
        sp = example_staypoints
        # select subset of sp such that no locations can be generated
        sp = sp.iloc[:3]

        warn_string = "No locations can be generated, returning empty locs."
        with pytest.warns(UserWarning, match=warn_string):
            sp, locs = sp.generate_locations(
                method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="user"
            )
        assert len(locs) == 0

    def test_parallel_computing(self, example_staypoints):
        """The result obtained with parallel computing should be identical."""
        sp = example_staypoints

        # without parallel computing code
        sp_ori, locs_ori = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="user", n_jobs=1
        )
        # using two cores
        sp_para, locs_para = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="user", n_jobs=2
        )

        # the result of parallel computing should be identical
        assert_geodataframe_equal(locs_ori, locs_para)
        assert_geodataframe_equal(sp_ori, sp_para)

    def test_extent_buffer(self):
        """Extent geometry shall be buffered with epsilon."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")

        epsilon = 100
        # haversine calculation using sklearn.metrics.pairwise_distances
        sp, locs = sp.generate_locations(
            method="dbscan", epsilon=epsilon, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )

        # use extent as geometry
        locs = gpd.GeoDataFrame(locs.drop(columns={"center"}), geometry="extent", crs="EPSG:4326")
        # WGS_1984_UTM_Zone_49N
        locs = locs.to_crs("epsg:32649")

        # area shall be buffered -> thus larger than the circle with buffer as radius
        assert (locs.area > epsilon**2 * np.pi).all()

    def test_dbscan_hav_euc(self):
        """Test if using haversine and euclidean distances will generate the same location result."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")

        # haversine calculation
        _, loc_har = sp.generate_locations(
            method="dbscan", epsilon=100, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )
        # WGS_1984
        sp = sp.set_crs("epsg:4326", allow_override=True)
        # WGS_1984_UTM_Zone_49N
        sp = sp.to_crs("epsg:32649")

        # euclidean calculation
        _, loc_eu = sp.generate_locations(
            method="dbscan", epsilon=100, num_samples=1, distance_metric="euclidean", agg_level="dataset"
        )

        assert len(loc_har) == len(loc_eu)

    def test_dbscan_haversine(self):
        """Test haversine dbscan location result with manually calling the DBSCAN method."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")

        # haversine calculation using sklearn.metrics.pairwise_distances
        sp, locs = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )

        # calculate pairwise haversine matrix and fed to dbscan
        sp_distance_matrix = calculate_distance_matrix(sp, dist_metric="haversine")
        db = DBSCAN(eps=10, min_samples=1, metric="precomputed")
        labels = db.fit_predict(sp_distance_matrix)

        assert len(set(locs.index)) == len(set(labels))

    def test_dbscan_loc(self):
        """Test haversine dbscan location result with manually grouping the locations method."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")
        sp, locs = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )

        # create locations as grouped staypoints, another way to create locations
        other_locs = []
        grouped_df = sp.groupby(["user_id", "location_id"])
        for combined_id, group in grouped_df:
            user_id, location_id = combined_id
            group.set_geometry(sp.geometry.name, inplace=True)

            if int(location_id) != -1:
                temp_loc = {}
                temp_loc["user_id"] = user_id
                temp_loc["id"] = location_id

                # point geometry of place
                temp_loc["center"] = Point(group.geometry.x.mean(), group.geometry.y.mean())
                other_locs.append(temp_loc)

        other_locs = gpd.GeoDataFrame(other_locs, columns=["user_id", "id", "center"], geometry="center", crs=sp.crs)
        other_locs.set_index("id", inplace=True)

        assert_geoseries_equal(other_locs["center"], locs["center"], check_less_precise=True)

    def test_dbscan_user_dataset(self):
        """Test user and dataset location generation."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")
        # take the first row and duplicate once
        sp = sp.head(1)
        sp = pd.concat([sp, sp], ignore_index=True)
        # assign a different user_id to the second row
        sp.iloc[1, 4] = 1

        # duplicate for a certain number
        sp = pd.concat([sp] * 6, ignore_index=True)
        _, locs_ds = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )
        _, locs_us = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="user"
        )
        loc_dataset_num = len(locs_ds.index.unique())
        loc_user_num = len(locs_us.index.unique())
        assert loc_dataset_num == 1
        assert loc_user_num == 2

    def test_user_locations_with_singleton_and_multi_staypoints(self):
        """User-level location generation should handle singleton and multi-staypoint locations together.

        The optimized user-level path skips the expensive dissolve operation for locations that contain only one
        staypoint, while still dissolving locations with multiple staypoints. This test keeps both cases in one input
        so center, extent, and staypoint linkage regressions are visible.
        """
        started_at = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
        finished_at = pd.Timestamp("1971-01-01 01:00:00", tz="utc")
        sp = ti.Staypoints(
            gpd.GeoDataFrame(
                [
                    {"id": 0, "user_id": 0, "started_at": started_at, "finished_at": finished_at, "geom": Point(0, 0)},
                    {"id": 1, "user_id": 0, "started_at": started_at, "finished_at": finished_at, "geom": Point(0, 0)},
                    {
                        "id": 2,
                        "user_id": 0,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "geom": Point(100, 100),
                    },
                    {
                        "id": 3,
                        "user_id": 1,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "geom": Point(200, 200),
                    },
                ],
                geometry="geom",
                crs="EPSG:2056",
            ).set_index("id")
        )

        linked_sp, locs = sp.generate_locations(
            method="dbscan", epsilon=1, num_samples=1, distance_metric="euclidean", agg_level="user"
        )

        assert len(locs) == 3
        assert linked_sp.loc[0, "location_id"] == linked_sp.loc[1, "location_id"]
        assert linked_sp.loc[2, "location_id"] != linked_sp.loc[0, "location_id"]
        assert linked_sp.loc[3, "location_id"] != linked_sp.loc[0, "location_id"]
        assert locs.geometry.notna().all()
        assert locs["extent"].notna().all()
        assert locs.loc[linked_sp.loc[2, "location_id"], "center"] == Point(100, 100)
        assert locs.loc[linked_sp.loc[3, "location_id"], "center"] == Point(200, 200)

    def test_crs(self, example_staypoints):
        """Test whether the crs of the output locations is set correctly."""
        sp = example_staypoints
        sp, locs = sp.generate_locations(method="dbscan", epsilon=20, num_samples=1)
        assert locs.crs == sp.crs

    def test_dbscan_min(self):
        """Test with small epsilon parameter."""
        pfs_file = os.path.join("tests", "data", "positionfixes.csv")
        pfs = ti.read_positionfixes_csv(pfs_file, sep=";", tz="utc", index_col="id", crs="epsg:4326")
        _, sp = pfs.as_positionfixes.generate_staypoints(
            method="sliding", gap_threshold=1e6, dist_threshold=0, time_threshold=0
        )
        _, locs_user = sp.generate_locations(method="dbscan", epsilon=1e-18, num_samples=1, agg_level="user")
        _, locs_data = sp.generate_locations(method="dbscan", epsilon=1e-18, num_samples=1, agg_level="dataset")
        # With small hyperparameters, clustering should not reduce the number
        assert len(locs_user) == len(sp)
        assert len(locs_data) == len(sp)

    def test_dbscan_max(self):
        """Test with large epsilon parameter."""
        pfs_file = os.path.join("tests", "data", "positionfixes.csv")
        pfs = ti.read_positionfixes_csv(pfs_file, sep=";", tz="utc", index_col="id", crs="epsg:4326")
        _, sp = pfs.as_positionfixes.generate_staypoints(
            method="sliding", gap_threshold=1e6, dist_threshold=0, time_threshold=0
        )
        warn_string = "No locations can be generated, returning empty locs."
        with pytest.warns(UserWarning, match=warn_string):
            _, locs_user = sp.generate_locations(method="dbscan", epsilon=1e18, num_samples=1000, agg_level="user")
            _, locs_data = sp.generate_locations(method="dbscan", epsilon=1e18, num_samples=1000, agg_level="dataset")
        # "With large epsilon, every user location is an outlier"
        assert len(locs_user) == 0
        assert len(locs_data) == 0

    def test_missing_link(self):
        """Test nan is assigned for missing link between sp and locs."""
        pfs_file = os.path.join("tests", "data", "positionfixes.csv")
        pfs = ti.read_positionfixes_csv(pfs_file, sep=";", tz="utc", index_col="id", crs="epsg:4326")
        _, sp = pfs.as_positionfixes.generate_staypoints(
            method="sliding", gap_threshold=1e6, dist_threshold=0, time_threshold=0
        )
        warn_string = "No locations can be generated, returning empty locs."
        with pytest.warns(UserWarning, match=warn_string):
            sp, _ = sp.generate_locations(method="dbscan", epsilon=1e18, num_samples=1000, agg_level="user")

        assert pd.isna(sp["location_id"]).any()

    def test_num_samples_high(self):
        """Test higher values of num_samples for generate_locations."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")
        sp_ns_5, _ = sp.generate_locations(epsilon=50, distance_metric="haversine", agg_level="user", num_samples=2)
        non_noise_sp = sp_ns_5[sp_ns_5["location_id"] != -1]

        # group_by_user_id and check that no two different user ids share a common location id
        grouped = list(non_noise_sp.groupby(["user_id"])["location_id"].unique())
        loc_set = []
        for loc_list in grouped:
            loc_set.append(set(loc_list))

        # we assert that the count of overlaps is equal to the count of users
        # (each user has overlap with the same user)
        assert sum([int(len(p & q) > 0) for p in loc_set for q in loc_set]) == len(loc_set)

    def test_num_samples_3(self):
        """Test with num_samples=3 to check if fully false pointLine_idx causes no error."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")
        # generate locations with num_samples=1 and num_samples=3 creates the same locations
        # but locations with only one or two staypoint are filtered out in the second run
        sp1, locs1 = sp.generate_locations(num_samples=1, distance_metric="haversine", agg_level="dataset")
        sp3, locs3 = sp.generate_locations(num_samples=3, distance_metric="haversine", agg_level="dataset")
        # get all location_ids with less than 3 staypoints
        f = sp1["location_id"].value_counts(dropna=False) < 3
        f = f[f].index  # get set of locations with less than 3 staypoints
        locs1 = locs1.iloc[locs1.index.difference(f)]  # drop locations with less than 3 staypoints
        locs1 = locs1.reset_index(drop=True)  # reset index to remove offset
        locs1.index.name = "id"  # reset index name
        assert_geodataframe_equal(locs1, locs3)
        map_dict = {}
        next_loc_id = 0
        for i, row in sp1.iterrows():
            val = row["location_id"]
            if val in f:  # means we have less than 3 staypoints
                sp1.at[i, "location_id"] = np.nan
            else:
                # remove offset we have in counting more locations
                if val not in map_dict:
                    map_dict[val] = next_loc_id
                    next_loc_id += 1
                sp1.at[i, "location_id"] = map_dict[val]
        assert_geodataframe_equal(sp1, sp3)

    def test_dtype_consistent(self):
        """Test the dtypes for the generated columns."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")
        #
        sp, locs = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )
        assert sp["user_id"].dtype == locs["user_id"].dtype
        assert sp["location_id"].dtype == "Int64"
        assert locs.index.dtype == "int64"
        # change the user_id to string
        sp["user_id"] = sp["user_id"].apply(lambda x: str(x))
        sp, locs = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=1, distance_metric="haversine", agg_level="dataset"
        )
        assert sp["user_id"].dtype == locs["user_id"].dtype
        assert sp["location_id"].dtype == "Int64"
        assert locs.index.dtype == "int64"

    def test_index_start(self):
        """Test the generated index start from 0 for different methods."""
        sp_file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        sp = ti.read_staypoints_csv(sp_file, tz="utc", index_col="id", crs="epsg:4326")

        # reproject to WGS_1984_UTM_Zone_49N
        sp = sp.to_crs("epsg:32649")

        distance_metric_ls = ["haversine", "euclidean"]
        agg_level_ls = ["dataset", "user"]
        for distance_metric in distance_metric_ls:
            for agg_level in agg_level_ls:
                _, locations = sp.generate_locations(
                    method="dbscan", epsilon=10, num_samples=1, distance_metric=distance_metric, agg_level=agg_level
                )
                assert (locations.index == np.arange(len(locations))).any()

    def test_print_progress_flag(self, capsys):
        """Test if the print_progress bar controls the printing behavior."""
        file = os.path.join("tests", "data", "geolife", "geolife_staypoints.csv")
        staypoints = ti.read_staypoints_csv(file, tz="utc", index_col="id", crs="epsg:4326")

        staypoints.generate_locations(print_progress=True)
        captured_print = capsys.readouterr()
        assert captured_print.err != ""

        staypoints.generate_locations(print_progress=False)
        captured_print = capsys.readouterr()
        assert captured_print.err == ""

    def test_index_stability(self, example_staypoints):
        """Test if the index of the staypoints remains stable"""
        sp = example_staypoints
        sp2, _ = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="user"
        )
        assert sp.index.equals(sp2.index)

    def test_location_ids_and_noise(self, example_staypoints):
        """Test if all test cases in the example_staypoints dataset get identified correctly.
        See docstring of example_staypoints for more information"""
        sp = example_staypoints
        sp2, _ = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="user"
        )
        assert sp2.loc[1, "location_id"] == sp2.loc[15, "location_id"]
        assert sp2.loc[5, "location_id"] == sp2.loc[6, "location_id"]
        assert sp2.loc[80, "location_id"] == sp2.loc[3, "location_id"]
        assert sp2.loc[1, "location_id"] != sp2.loc[6, "location_id"]
        assert sp2.loc[1, "location_id"] != sp2.loc[80, "location_id"]

        assert sp2.loc[[2, 7], "location_id"].isnull().all()

    def test_location_ids_and_noise_dataset(self, example_staypoints):
        """Test if all test cases in the example_staypoints dataset get identified correctly.
        See docstring of example_staypoints for more information"""
        sp = example_staypoints
        sp2, _ = sp.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="dataset"
        )

        assert (sp2.loc[[5, 6, 80, 3], "location_id"] == sp2.loc[5, "location_id"]).all()
        assert sp2.loc[1, "location_id"] == sp2.loc[15, "location_id"]
        assert sp2.loc[1, "location_id"] != sp2.loc[5, "location_id"]

        assert sp2.loc[[2, 7], "location_id"].isnull().all()

    def test_agg_level_error(self, example_staypoints):
        """Test if unknown "agg_level" raises ValueError"""
        agg_level = "unknown"
        error_msg = f"agg_level '{agg_level}' is unknown. Supported values are ['user', 'dataset']."
        with pytest.raises(ValueError) as e:
            example_staypoints.generate_locations(method="dbscan", agg_level="unkown")
            assert error_msg == str(e.value)

    def test_method_error(self, example_staypoints):
        """Test if unknown "method" raises ValueError"""
        method = "unknown"
        error_msg = f"method '{method}' is unknown. Supported values are ['dbscan']."
        with pytest.raises(ValueError) as e:
            example_staypoints.generate_locations(method="unknown")
            assert error_msg == str(e.value)

    def test_activity_flag(self, example_staypoints):
        """Test if only activity staypoints are used if flag is set."""
        # take out staypoint 6 that should have been merged with 2, 15
        sp = example_staypoints
        data = [True, True, True, True, False, True, True, True]
        idx = [1, 2, 3, 5, 6, 7, 15, 80]
        activities = pd.Series(data, index=idx)
        sp["activity"] = activities
        sp, _ = sp.generate_locations(
            method="dbscan",
            epsilon=10,
            num_samples=2,
            distance_metric="haversine",
            agg_level="user",
            activities_only=True,
        )
        assert sp.loc[1, "location_id"] == sp.loc[15, "location_id"]
        assert sp.loc[2, "location_id"] is pd.NA

    def test_activity_flag_missing_column(self, example_staypoints):
        """Test if KeyError is raised if `activity` column is missing"""
        msg = 'staypoints must contain column "activity" if "activities_only" flag is set.'
        with pytest.raises(KeyError, match=msg):
            example_staypoints.generate_locations(activities_only=True)

    def test_location_type(self, example_staypoints):
        """Test that returned locations is of type Locations"""
        _, locs = example_staypoints.generate_locations(
            method="dbscan", epsilon=10, num_samples=2, distance_metric="haversine", agg_level="dataset"
        )
        assert isinstance(locs, ti.Locations)


class TestMergeStaypoints:
    @pytest.mark.parametrize("ids", [[1, 1], [1, None]], ids=["duplicate", "missing"])
    def test_invalid_staypoint_ids(self, example_staypoints_merge, ids):
        """A duplicated or missing group key must not merge or drop another user's staypoint."""
        sp, tpls = example_staypoints_merge
        sp = sp.loc[[1, 3]].copy()  # One staypoint per user, at different locations.
        sp.index = pd.Index(ids, name="id")

        with pytest.raises(ValueError, match="Staypoint IDs must be unique and non-missing"):
            sp.merge_staypoints(tpls)

    def test_merge_staypoints(self, example_staypoints_merge):
        """Test staypoint merging."""
        sp, tpls = example_staypoints_merge
        # first test with empty tpls
        merged_sp = sp.merge_staypoints(tpls, agg={"geom": "first"})
        merged_sp = merged_sp.reindex(columns=sp.columns)
        assert len(merged_sp) == len(sp) - 3
        # some staypoints stay the same (not merged)
        assert (merged_sp.loc[1] == sp.loc[1]).all()
        assert (merged_sp.loc[5] == sp.loc[5]).all()
        assert (merged_sp.loc[3] == sp.loc[3]).all()

    def test_merge_staypoints_triplegs(self, example_triplegs_merge):
        """Test staypoint merging with triplegs inbetween"""
        # get triplegs inbetween
        sp, tpls = example_triplegs_merge
        merged_sp_with_tpls = sp.merge_staypoints(tpls)
        # assert that staypoint 6 and 15 were not merged because of tpls inbetween
        assert len(merged_sp_with_tpls) == len(sp) - 2
        # 15 should not be merged
        assert 15 in merged_sp_with_tpls.index

    def test_merge_staypoints_time(self, example_staypoints_merge):
        """Test if all merged staypoints have the correct start and end time"""
        sp, tpls = example_staypoints_merge
        merged_sp = sp.merge_staypoints(tpls)
        # user 1 - id 7 and 80 merged
        assert sp.loc[7, "started_at"] == merged_sp.loc[7, "started_at"]
        assert sp.loc[80, "finished_at"] == merged_sp.loc[7, "finished_at"]
        # user 0 - id 2,6, and 15 merged
        assert sp.loc[2, "started_at"] == merged_sp.loc[2, "started_at"]
        assert sp.loc[15, "finished_at"] == merged_sp.loc[2, "finished_at"]

    def test_merge_staypoints_max_time_gap(self, example_staypoints_merge):
        """Test it the max_time_gap argument works correctly"""
        sp, tpls = example_staypoints_merge
        merged_sp = sp.merge_staypoints(tpls, max_time_gap="2h")
        assert len(merged_sp) == len(sp) - 4
        # user 0 - id 5, 2,6, and 15 merged
        assert sp.loc[5, "started_at"] == merged_sp.loc[5, "started_at"]
        assert sp.loc[15, "finished_at"] == merged_sp.loc[5, "finished_at"]

    def test_merge_staypoints_time_gap_error(self, example_staypoints_merge):
        sp, tpls = example_staypoints_merge
        # check that an int as max time gap raises a TypeError
        with pytest.raises(Exception) as e_info:
            sp.merge_staypoints(tpls, max_time_gap=2)
            assert e_info == "Parameter max_time_gap must be either of type String or pd.Timedelta!"
        # check that an timedelta as max time gap works
        _ = sp.merge_staypoints(tpls, max_time_gap=pd.to_timedelta("1h"))

    def test_merge_staypoints_agg(self, example_staypoints_merge):
        """Test whether the user can specify the aggregation mode"""
        aggregation_dict = {"geom": "first", "finished_at": "first"}

        sp, tpls = example_staypoints_merge
        merged_sp = sp.merge_staypoints(tpls, agg=aggregation_dict)

        # in contrast to the test above, the first of (7,80) should now be used for finished at
        assert sp.loc[7, "finished_at"] == merged_sp.loc[7, "finished_at"]
        assert sp.loc[2, "finished_at"] == merged_sp.loc[2, "finished_at"]
        # the geom should correspond to the first one
        assert sp.loc[7, "geom"] == merged_sp.loc[7, "geom"]
        assert sp.loc[2, "geom"] == merged_sp.loc[2, "geom"]

    def test_merge_staypoints_error(self, example_staypoints_merge):
        sp, tpls = example_staypoints_merge
        sp.drop(columns=["location_id"], inplace=True)
        with pytest.raises(AssertionError) as excinfo:
            _ = sp.merge_staypoints(tpls)

        assert "Staypoints must contain column location_id" in str(excinfo.value)

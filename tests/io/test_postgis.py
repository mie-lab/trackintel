import datetime
import os

import geopandas as gpd
from geopandas.testing import assert_geodataframe_equal
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
import sqlalchemy
from sqlalchemy import create_engine

from shapely.geometry import LineString, MultiPoint, Point, Polygon

import trackintel as ti


@pytest.mark.parametrize(
    "reader_name",
    [
        "read_positionfixes_postgis",
        "read_triplegs_postgis",
        "read_staypoints_postgis",
        "read_locations_postgis",
        "read_trips_postgis",
        "read_tours_postgis",
    ],
)
def test_chunked_reads_are_rejected_before_query(reader_name, monkeypatch):
    def fail_if_queried(*args, **kwargs):
        pytest.fail("Unsupported chunked reads must not query the database")

    monkeypatch.setattr(gpd.GeoDataFrame, "from_postgis", fail_if_queried)
    monkeypatch.setattr(pd, "read_sql", fail_if_queried)
    reader = getattr(ti.io, reader_name)
    with pytest.raises(NotImplementedError, match="chunksize.*not supported"):
        reader("SELECT * FROM data", object(), index_col="id", chunksize=10)


def test_chunked_read_rejected_before_opening_connection(monkeypatch):
    def fail_if_connected(*args, **kwargs):
        pytest.fail("Unsupported chunked reads must not open a connection")

    monkeypatch.setattr("trackintel.io.postgis.create_engine", fail_if_connected)
    with pytest.raises(NotImplementedError, match="chunksize.*not supported"):
        ti.io.read_trips_postgis("SELECT * FROM trips", "postgresql://unused", None, None, "id", True, None, None, 10)


@pytest.mark.parametrize("kind", ["positionfixes", "triplegs", "staypoints", "locations", "trips", "tours"])
def test_unchunked_read_passes_through(kind, monkeypatch):
    data = object()
    result = object()

    def read(*args, **kwargs):
        assert kwargs["chunksize"] is None
        return data

    def convert(value, **kwargs):
        assert value is data
        return result

    monkeypatch.setattr(gpd.GeoDataFrame, "from_postgis", read)
    monkeypatch.setattr(pd, "read_sql", read)
    monkeypatch.setattr(ti.io, f"read_{kind}_gpd", convert)
    reader = getattr(ti.io, f"read_{kind}_postgis")
    assert reader("SELECT * FROM data", object(), index_col="id") is result


@pytest.fixture()
def conn_postgis():
    """
    Initiates a connection to a postGIS database that must already exist.

    Yields
    -------
    conn_string, con
    """
    psycopg2 = pytest.importorskip("psycopg2")

    dbname = "test_geopandas"
    user = os.environ.get("PGUSER")
    password = "postgres"
    host = os.environ.get("PGHOST")
    port = os.environ.get("PGPORT")
    conn_string = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"

    try:
        con = psycopg2.connect(conn_string)
    except psycopg2.OperationalError:
        try:
            # psycopg2.connect may gives operational error due to
            # unsupported frontend protocol in conda environment.
            # https://stackoverflow.com/questions/61081102/psycopg2-connect-gives-operational-error-unsupported-frontend-protocol
            conn_string = conn_string + "?sslmode=disable"
            con = psycopg2.connect(conn_string)
        except psycopg2.OperationalError:
            pytest.skip("Cannot connect with postgresql database")

    yield conn_string, con
    con.close()


@pytest.fixture
def example_positionfixes():
    """Positionfixes to load into the database."""
    p1 = Point(8.5067847, 47.4)
    p2 = Point(8.5067847, 47.5)
    p3 = Point(8.5067847, 47.6)

    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")

    list_dict = [
        {"user_id": 0, "tracked_at": t1, "geom": p1},
        {"user_id": 0, "tracked_at": t2, "geom": p2},
        {"user_id": 1, "tracked_at": t3, "geom": p3},
    ]
    pfs = ti.Positionfixes(data=list_dict, geometry="geom", crs="EPSG:4326")
    pfs.index.name = "id"
    return pfs


@pytest.fixture
def example_staypoints():
    """Staypoints to load into the database."""
    p1 = Point(8.5067847, 47.4)
    p2 = Point(8.5067847, 47.5)
    p3 = Point(8.5067847, 47.6)

    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")
    one_hour = datetime.timedelta(hours=1)

    list_dict = [
        {"user_id": 0, "started_at": t1, "finished_at": t2, "geom": p1},
        {"user_id": 0, "started_at": t2, "finished_at": t3, "geom": p2},
        {"user_id": 1, "started_at": t3, "finished_at": t3 + one_hour, "geom": p3},
    ]
    sp = ti.Staypoints(data=list_dict, geometry="geom", crs="EPSG:4326")
    sp.index.name = "id"
    return sp


@pytest.fixture
def example_triplegs():
    """Triplegs to load into the database."""
    # three linestring geometries that are only slightly different (last coordinate)
    g1 = LineString([(13.476808430, 48.573711823), (11.5675446, 48.1485459), (8.5067847, 47.4)])
    g2 = LineString([(13.476808430, 48.573711823), (11.5675446, 48.1485459), (8.5067847, 47.5)])
    g3 = LineString([(13.476808430, 48.573711823), (11.5675446, 48.1485459), (8.5067847, 47.6)])

    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")
    one_hour = datetime.timedelta(hours=1)

    list_dict = [
        {"id": 0, "user_id": 0, "started_at": t1, "finished_at": t2, "geom": g1},
        {"id": 1, "user_id": 0, "started_at": t2, "finished_at": t3, "geom": g2},
        {"id": 2, "user_id": 1, "started_at": t3, "finished_at": t3 + one_hour, "geom": g3},
    ]

    tpls = ti.Triplegs(data=list_dict, geometry="geom", crs="EPSG:4326")
    tpls.set_index("id", inplace=True)

    return tpls


@pytest.fixture
def example_locations():
    """Locations to load into the database."""
    p1 = Point(8.5067847, 47.4)
    p2 = Point(8.5067847, 47.5)
    p3 = Point(8.5067847, 47.6)

    list_dict = [
        {"user_id": 0, "center": p1},
        {"user_id": 0, "center": p2},
        {"user_id": 1, "center": p3},
    ]
    locs = ti.Locations(data=list_dict, geometry="center", crs="EPSG:4326")
    locs.index.name = "id"
    return locs


@pytest.fixture
def example_trips():
    """Trips to load into the database."""
    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")
    h = datetime.timedelta(hours=1)

    list_dict = [
        {"user_id": 0, "started_at": t1, "finished_at": t2, "origin_staypoint_id": 0, "destination_staypoint_id": 1},
        {"user_id": 0, "started_at": t2, "finished_at": t3, "origin_staypoint_id": 1, "destination_staypoint_id": 2},
        {
            "user_id": 1,
            "started_at": t3,
            "finished_at": t3 + h,
            "origin_staypoint_id": 0,
            "destination_staypoint_id": 1,
        },
    ]
    trips = ti.Trips(data=list_dict)
    trips.index.name = "id"
    return trips


@pytest.fixture
def example_tours():
    """Tours to load into the database."""
    t1 = pd.Timestamp("1971-01-01 00:00:00", tz="utc")
    t2 = pd.Timestamp("1971-01-01 05:00:00", tz="utc")
    t3 = pd.Timestamp("1971-01-02 07:00:00", tz="utc")
    h = datetime.timedelta(hours=1)

    list_dict = [
        {"user_id": 0, "started_at": t1, "finished_at": t1 + h},
        {"user_id": 0, "started_at": t2, "finished_at": t2 + h},
        {"user_id": 1, "started_at": t3, "finished_at": t3 + h},
    ]
    tours = ti.Tours(data=list_dict)
    tours.index.name = "id"
    return tours


def del_table(con, table):
    """Delete table in con."""
    try:
        cursor = con.cursor()
        cursor.execute(f"DROP TABLE IF EXISTS {table}")
    finally:
        cursor.close()
        con.commit()


def get_table_schema(con, table):
    """Get Schema of an SQL table (column names, datatypes)"""
    # https://stackoverflow.com/questions/20194806/how-to-get-a-list-column-names-and-datatypes-of-a-table-in-postgresql
    query = f"""
    SELECT
        a.attname as "Column",
        pg_catalog.format_type(a.atttypid, a.atttypmod) as "Datatype"
    FROM
        pg_catalog.pg_attribute a
    WHERE
        a.attnum > 0
        AND NOT a.attisdropped
        AND a.attrelid = (
            SELECT c.oid
            FROM pg_catalog.pg_class c
                LEFT JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relname ~ '^{table}$'
                AND pg_catalog.pg_table_is_visible(c.oid)
        );"""
    cur = con.cursor()
    cur.execute(query)
    schema = cur.fetchall()
    column, datatype = map(list, zip(*schema))
    return column, datatype


def get_tuple_count(con, table):
    """Return the count of entries in sql table."""
    query = f"""
    SELECT COUNT(*)
    FROM {table}
    """
    cur = con.cursor()
    cur.execute(query)
    count = cur.fetchall()
    return count[0][0]


def _get_srid(gdf):
    """Extract srid from gdf and default to -1 if there isn't one.

    Parameters
    ----------
    gdf : GeoDataFrame

    Returns
    -------
    int
    """
    if gdf.crs is not None:
        return gdf.crs.to_epsg()
    return -1


class TestPositionfixes:
    def test_write(self, example_positionfixes, conn_postgis):
        """Test if write of positionfixes create correct schema in database."""
        pfs = example_positionfixes.copy()
        conn_string, conn = conn_postgis
        table = "positionfixes"
        try:
            pfs.as_positionfixes.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = pfs.columns.tolist() + [pfs.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(pfs)
            geom_schema = f"geometry(Point,{srid})"
            assert geom_schema in dtypes
        finally:
            del_table(conn, table)

    def test_read(self, example_positionfixes, conn_postgis):
        """Test if positionfixes written to and read back from database are the same."""
        pfs = example_positionfixes.copy()
        conn_string, conn = conn_postgis
        table = "positionfixes"
        sql = f"SELECT * FROM {table}"
        geom_col = pfs.geometry.name

        try:
            pfs.as_positionfixes.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                pfs_db = ti.io.read_positionfixes_postgis(sql, conn, geom_col)
            pfs_db = pfs_db.set_index("id")
            assert_geodataframe_equal(pfs, pfs_db)
        finally:
            del_table(conn, table)

    def test_no_crs(self, example_positionfixes, conn_postgis):
        """Test if writing reading to postgis also works correctly without CRS."""
        pfs = example_positionfixes.copy()
        conn_string, conn = conn_postgis
        table = "positionfixes"
        sql = f"SELECT * FROM {table}"
        geom_col = pfs.geometry.name
        pfs = pfs.set_crs(None, allow_override=True)
        no_crs_warning = "Could not parse CRS from the GeoDataFrame. Inserting data without defined CRS."
        try:
            with pytest.warns(UserWarning, match=no_crs_warning):
                pfs.as_positionfixes.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                pfs_db = ti.io.read_positionfixes_postgis(sql, conn, geom_col)
            pfs_db = pfs_db.set_index("id")
            assert_geodataframe_equal(pfs, pfs_db)
        finally:
            del_table(conn, table)

    def test_non_standard_column_names(self, example_positionfixes, conn_postgis):
        """Test renaming handled by read_positionfixes_gpd()."""
        pfs = example_positionfixes.copy()
        conn_string, conn = conn_postgis
        table = "positionfixes"
        sql = f"SELECT * FROM {table}"
        geom_col = pfs.geometry.name
        rename_dict = {"user_id": "USER", "tracked_at": "time"}
        pfs.rename(rename_dict, inplace=True)
        try:
            pfs.as_positionfixes.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                pfs_db = ti.io.read_positionfixes_postgis(sql, conn, geom_col, index_col="id", read_gpd_kws=rename_dict)
            assert_geodataframe_equal(example_positionfixes, pfs_db)
        finally:
            del_table(conn, table)

    def test_daylight_saving_tz(self, example_positionfixes, conn_postgis):
        """Test if function can handle different tz informations in one column.

        PostgreSQL saves all its datetimes in UTC and then on exports them to the local timezone.
        That all works fine except when the local timezone changed in the past for example with daylight saving.
        """
        pfs = example_positionfixes.copy()
        conn_string, conn = conn_postgis
        table = "positionfixes"
        sql = f"SELECT * FROM {table}"
        t1 = pd.Timestamp("2021-08-01 16:00:00", tz="utc")  # summer time
        t2 = pd.Timestamp("2021-08-01 15:00:00", tz="utc")  # summer time
        t3 = pd.Timestamp("2021-02-01 14:00:00", tz="utc")  # winter time
        pfs["tracked_at"] = [t1, t2, t3]
        geom_col = pfs.geometry.name
        try:
            pfs.as_positionfixes.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                pfs_db = ti.io.read_positionfixes_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(pfs, pfs_db)
        finally:
            del_table(conn, table)


class TestTriplegs:
    def test_write(self, example_triplegs, conn_postgis):
        """Test if write of triplegs create correct schema in database."""
        tpls = example_triplegs.copy()
        conn_string, conn = conn_postgis
        table = "triplegs"
        try:
            tpls.as_triplegs.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = tpls.columns.tolist() + [tpls.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(tpls)
            geom_schema = f"geometry(LineString,{srid})"
            assert geom_schema in dtypes
        finally:
            del_table(conn, table)

    def test_read(self, example_triplegs, conn_postgis):
        """Test if triplegs written to and read back from database are the same."""
        tpls = example_triplegs.copy()
        conn_string, conn = conn_postgis
        table = "triplegs"
        sql = f"SELECT * FROM {table}"
        geom_col = tpls.geometry.name

        try:
            tpls.as_triplegs.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                tpls_db = ti.io.read_triplegs_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(tpls, tpls_db)
        finally:
            del_table(conn, table)

    def test_no_crs(self, example_triplegs, conn_postgis):
        """Test if writing reading to postgis also works correctly without CRS."""
        tpls = example_triplegs.copy()
        conn_string, conn = conn_postgis
        table = "triplegs"
        sql = f"SELECT * FROM {table}"
        geom_col = tpls.geometry.name
        tpls = tpls.set_crs(None, allow_override=True)

        no_crs_warning = "Could not parse CRS from the GeoDataFrame. Inserting data without defined CRS."
        try:
            with pytest.warns(UserWarning, match=no_crs_warning):
                tpls.as_triplegs.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                tpls_db = ti.io.read_triplegs_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(tpls, tpls_db)
        finally:
            del_table(conn, table)

    def test_non_standard_column_names(self, example_triplegs, conn_postgis):
        """Test renaming handled by read_triplegs_gpd()."""
        tpls = example_triplegs.copy()
        conn_string, conn = conn_postgis
        table = "triplegs"
        sql = f"SELECT * FROM {table}"
        geom_col = tpls.geometry.name
        rename_dict = {"user_id": "USER", "started_at": "start_time", "finished_at": "end_time"}
        tpls.rename(rename_dict, inplace=True)
        try:
            tpls.as_triplegs.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                tpls_db = ti.io.read_triplegs_postgis(sql, conn, geom_col, index_col="id", read_gpd_kws=rename_dict)
            assert_geodataframe_equal(example_triplegs, tpls_db)
        finally:
            del_table(conn, table)


class TestStaypoints:
    def test_write(self, example_staypoints, conn_postgis):
        """Test if write of staypoints create correct schema in database."""
        sp = example_staypoints
        conn_string, conn = conn_postgis
        table = "staypoints"
        try:
            sp.as_staypoints.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = sp.columns.tolist() + [sp.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(sp)
            geom_schema = f"geometry(Point,{srid})"
            assert geom_schema in dtypes
        finally:
            del_table(conn, table)

    def test_read(self, example_staypoints, conn_postgis):
        """Test if staypoints written to and read back from database are the same."""
        sp = example_staypoints
        conn_string, conn = conn_postgis
        table = "staypoints"
        sql = f"SELECT * FROM {table}"
        geom_col = sp.geometry.name

        try:
            sp.as_staypoints.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                sp_db = ti.io.read_staypoints_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(sp, sp_db)
        finally:
            del_table(conn, table)

    def test_no_crs(self, example_staypoints, conn_postgis):
        """Test if writing reading to postgis also works correctly without CRS."""
        sp = example_staypoints
        conn_string, conn = conn_postgis
        table = "staypoints"
        sql = f"SELECT * FROM {table}"
        geom_col = example_staypoints.geometry.name
        sp = sp.set_crs(None, allow_override=True)

        no_crs_warning = "Could not parse CRS from the GeoDataFrame. Inserting data without defined CRS."
        try:
            with pytest.warns(UserWarning, match=no_crs_warning):
                sp.as_staypoints.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                sp_db = ti.io.read_staypoints_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(sp, sp_db)
        finally:
            del_table(conn, table)


class TestLocations:
    def test_write(self, example_locations, conn_postgis):
        """Test if write of locations create correct schema in database."""
        locs = example_locations.copy()
        conn_string, conn = conn_postgis
        table = "locations"
        try:
            locs.as_locations.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = locs.columns.tolist() + [locs.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(locs)
            geom_schema = f"geometry(Point,{srid})"
            assert geom_schema in dtypes
        finally:
            del_table(conn, table)

    def test_read(self, example_locations, conn_postgis):
        """Test if locations written to and read back from database are the same."""
        locs = example_locations.copy()
        conn_string, conn = conn_postgis
        table = "locations"
        sql = f"SELECT * FROM {table}"
        geom_col = locs.geometry.name

        try:
            locs.as_locations.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                locs_db = ti.io.read_locations_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(locs, locs_db)
        finally:
            del_table(conn, table)

    def test_no_crs(self, example_locations, conn_postgis):
        """Test if writing reading to postgis also works correctly without CRS."""
        locs = example_locations.copy()
        conn_string, conn = conn_postgis
        table = "locations"
        sql = f"SELECT * FROM {table}"
        geom_col = locs.geometry.name
        locs = locs.set_crs(None, allow_override=True)

        no_crs_warning = "Could not parse CRS from the GeoDataFrame. Inserting data without defined CRS."
        try:
            with pytest.warns(UserWarning, match=no_crs_warning):
                locs.as_locations.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                locs_db = ti.io.read_locations_postgis(sql, conn, geom_col, index_col="id")
            assert_geodataframe_equal(locs, locs_db)
        finally:
            del_table(conn, table)

    def test_write_extent(self, example_locations, conn_postgis):
        """Test if extent geometry is handled correctly."""
        conn_string, conn = conn_postgis
        table = "locations"
        coords = [[8.45, 47.6], [8.45, 47.4], [8.55, 47.4], [8.55, 47.6], [8.45, 47.6]]
        extent = Polygon(coords)
        example_locations["extent"] = extent  # broadcasting
        example_locations["extent"] = gpd.GeoSeries(example_locations["extent"])  # dtype
        try:
            example_locations.as_locations.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = example_locations.columns.tolist() + [example_locations.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(example_locations)
            geom_schema_center = f"geometry(Point,{srid})"
            geom_schema_extent = f"geometry(Polygon,{srid})"
            assert geom_schema_center in dtypes
            assert geom_schema_extent in dtypes
        finally:
            del_table(conn, table)

    def test_read_extent(self, example_locations, conn_postgis):
        """Test if extent geometry can be read correctly."""
        conn_string, conn = conn_postgis
        table = "locations"
        sql = f"SELECT * FROM {table}"
        coords = [[8.45, 47.6], [8.45, 47.4], [8.55, 47.4], [8.55, 47.6], [8.45, 47.6]]
        extent = Polygon(coords)
        example_locations["extent"] = extent  # broadcasting
        example_locations["extent"] = gpd.GeoSeries(example_locations["extent"])  # dtype
        try:
            example_locations.as_locations.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                locs_db = ti.io.read_locations_postgis(sql, conn, extent="extent", index_col="id")
            assert_geodataframe_equal(example_locations, locs_db)
        finally:
            del_table(conn, table)

    def test_non_standard_column_names(self, example_locations, conn_postgis):
        """Test renaming handled by read_locations_gpd()."""
        locs = example_locations.copy()
        conn_string, conn = conn_postgis
        table = "locations"
        sql = f"SELECT * FROM {table}"
        rename_dict = {"user_id": "USER", "center": "geom"}
        locs.rename(rename_dict, inplace=True)
        del rename_dict["center"]
        geom_col = locs.geometry.name
        try:
            locs.as_locations.to_postgis(table, conn_string)
            with pytest.warns(UserWarning):
                tpls_db = ti.io.read_locations_postgis(sql, conn, geom_col, index_col="id", read_gpd_kws=rename_dict)
            assert_geodataframe_equal(example_locations, tpls_db)
        finally:
            del_table(conn, table)


class TestTrips:
    def test_write(self, example_trips, conn_postgis):
        """Test if write of locations create correct schema in database."""
        trips = example_trips.copy()
        conn_string, conn = conn_postgis
        table = "trips"
        try:
            trips.as_trips.to_postgis(table, create_engine(conn_string))
            columns_db, _ = get_table_schema(conn, table)
            columns = trips.columns.tolist() + [trips.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
        finally:
            del_table(conn, table)

    def test_read(self, example_trips, conn_postgis):
        """Test if trips written to and read back from database are the same."""
        trips = example_trips.copy()
        conn_string, conn = conn_postgis
        table = "trips"
        sql = f"SELECT * FROM {table}"

        try:
            trips.as_trips.to_postgis(table, create_engine(conn_string))
            with pytest.warns(UserWarning):
                trips_db = ti.io.read_trips_postgis(sql, conn, index_col="id")
            assert_frame_equal(trips, trips_db)
        finally:
            del_table(conn, table)

    def test_non_standard_column_names(self, example_trips, conn_postgis):
        """Test renaming handled by read_trips_gpd()."""
        trips = example_trips.copy()
        conn_string, conn = conn_postgis
        table = "trips"
        sql = f"SELECT * FROM {table}"
        rename_dict = {
            "started_at": "start_time",
            "finished_at": "end_time",
            "user_id": "USER",
            "origin_staypoint_id": "ORIGIN",
            "destination_staypoint_id": "DEST",
        }
        trips.rename(rename_dict, inplace=True)
        try:
            trips.as_trips.to_postgis(table, create_engine(conn_string))
            with pytest.warns(UserWarning):
                tpls_db = ti.io.read_trips_postgis(sql, conn, index_col="id", read_gpd_kws=rename_dict)
            assert_frame_equal(example_trips, tpls_db)
        finally:
            del_table(conn, table)

    def test_write_with_geometry(self, example_trips, conn_postgis):
        """Test if write of trips with geometry creates correct schema in database."""
        mp1 = MultiPoint([(0.0, 0.0), (1.0, 1.0)])
        mp2 = MultiPoint([(2.0, 2.0), (3.0, 3.0)])
        trips = gpd.GeoDataFrame(example_trips, copy=True, geometry=[mp1, mp2, mp2], crs="EPSG:4326")
        conn_string, conn = conn_postgis
        table = "positionfixes"
        try:
            trips.as_trips.to_postgis(table, conn_string)
            columns_db, dtypes = get_table_schema(conn, table)
            columns = trips.columns.tolist() + [trips.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
            srid = _get_srid(trips)
            geom_schema = f"geometry(MultiPoint,{srid})"
            assert geom_schema in dtypes
        finally:
            del_table(conn, table)

    def test_read_with_geometry(self, example_trips, conn_postgis):
        """Test if read with geometry works."""
        mp1 = MultiPoint([(0.0, 0.0), (1.0, 1.0)])
        mp2 = MultiPoint([(2.0, 2.0), (3.0, 3.0)])
        trips = ti.Trips(example_trips, copy=True, geometry=[mp1, mp2, mp2], crs="EPSG:4326")
        conn_string, conn = conn_postgis
        table = "trips"
        sql = f"SELECT * FROM {table}"
        geom_col = trips.geometry.name

        try:
            trips.as_trips.to_postgis(table, create_engine(conn_string))
            with pytest.warns(UserWarning):
                locs_db = ti.io.read_trips_postgis(sql, conn, geom_col=geom_col, index_col="id")
            assert_geodataframe_equal(trips, locs_db)
        finally:
            del_table(conn, table)


class TestTours:
    """Test of postgis functions for tours."""

    def test_write(self, example_tours, conn_postgis):
        """Test if write of tours create correct schema in database."""
        tours = example_tours
        conn_string, conn = conn_postgis
        table = "tours"
        try:
            tours.as_tours.to_postgis(table, create_engine(conn_string))
            columns_db, _ = get_table_schema(conn, table)
            columns = tours.columns.tolist() + [tours.index.name]
            assert len(columns_db) == len(columns)
            assert set(columns_db) == set(columns)
        finally:
            del_table(conn, table)

    def test_read(self, example_tours, conn_postgis):
        """Test if tours written to and read back from database are the same."""
        tours = example_tours
        conn_string, conn = conn_postgis
        table = "tours"
        sql = f"SELECT * FROM {table}"

        engine = create_engine(conn_string)
        try:
            tours.as_tours.to_postgis(table, engine)
            with pytest.warns(UserWarning):
                tours_db = ti.io.read_tours_postgis(sql, conn, index_col="id")
            assert_frame_equal(tours, tours_db)
        finally:
            del_table(conn, table)

    def test_no_crs(self, example_tours, conn_postgis):
        """Test if writing reading to postgis also works correctly without CRS."""
        tours = example_tours
        conn_string, conn = conn_postgis
        table = "tours"
        sql = f"SELECT * FROM {table}"

        engine = create_engine(conn_string)
        try:
            tours.as_tours.to_postgis(table, engine)
            with pytest.warns(UserWarning):
                tours_db = ti.io.read_tours_postgis(sql, conn, index_col="id")
            assert_frame_equal(tours, tours_db)
        finally:
            del_table(conn, table)

    def test_trips_column(self, example_tours, conn_postgis):
        """Test if list of trips is read correctly."""
        tours = example_tours
        tours["trips"] = [[1 + i, 10 + i, 100 + i] for i in range(len(tours))]
        conn_string, conn = conn_postgis
        table = "tours"
        sql = f"SELECT * FROM {table}"

        engine = create_engine(conn_string)
        try:
            tours.as_tours.to_postgis(table, engine)
            with pytest.warns(UserWarning):
                tours_db = ti.io.read_tours_postgis(sql, conn, index_col="id")
            assert_frame_equal(tours, tours_db)
        finally:
            del_table(conn, table)


class TestGetSrid:
    def test_srid(self, example_positionfixes):
        """Test if `_get_srid` returns the correct srid."""
        gdf = example_positionfixes.copy()
        gdf = gdf.set_crs(None, allow_override=True)
        assert _get_srid(gdf) == -1
        srid = 3857
        gdf.set_crs(f"epsg:{srid}", inplace=True)
        assert _get_srid(gdf) == srid


class Test_Handle_Con_String:
    def test_conn_string(self, conn_postgis):
        """Test if decorator opens a connection with connection string and closes it."""
        conn_string, _ = conn_postgis

        @ti.io.postgis._handle_con_string
        def wrapped(con):
            assert isinstance(con, sqlalchemy.engine.Connection)
            assert not con.closed
            return con

        assert wrapped(conn_string).closed

    def test_conn(self, conn_postgis):
        """Test handeling of connection input"""
        _, conn = conn_postgis

        @ti.io.postgis._handle_con_string
        def wrapped(con):
            assert con is conn

        wrapped(conn)

import h5py
import numpy as np
import pytest

import xdas as xd
from xdas.virtual.hdf5 import (
    Selection,
    Selectors,
    SingleSelector,
    SliceSelector,
    VirtualArray,
    VirtualLayout,
    VirtualSource,
    VirtualStack,
    _to_human,
)


class TestFunctional:  # TODO: move elsewhere
    def test_all(self, tmp_path):
        expected = xd.testing.dummy()
        chunks = xd.split(expected, 3)
        for index, chunk in enumerate(chunks, start=1):
            chunk.to_netcdf(tmp_path / f"{index:03d}.nc")

        da = xd.open(tmp_path / "002.nc")
        datasource = da.data
        assert np.allclose(np.asarray(datasource[0]), da.load().values[0])
        assert np.allclose(np.asarray(datasource[0][1]), da.load().values[0][1])
        assert np.allclose(np.asarray(datasource[:, 0][1]), da.load().values[:, 0][1])
        assert np.allclose(np.asarray(datasource[:, 0][1]), da.load().values[:, 0][1])
        assert np.allclose(np.asarray(datasource[10:][1]), da.load().values[10:][1])
        with pytest.raises(IndexError):
            datasource[1, 2, 3]
        assert np.allclose(np.asarray(datasource[10:][1]), da.load().values[10:][1])
        assert array_identical(da.load().data, da.load().data)
        da1 = da.sel(
            time=slice("2023-01-01T00:00:03", None),
            distance=slice(1000, None),
        ).load()
        da2 = da.load().sel(
            time=slice("2023-01-01T00:00:03", None),
            distance=slice(1000, None),
        )
        assert da1.equals(da2)

    def test_dtypes(self, tmp_path):
        dtypes = (
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.float16,
            np.float32,
            np.float64,
            np.complex64,
            np.complex128,
        )
        for dtype in dtypes:
            expected = xd.DataArray(np.zeros((3, 5), dtype=dtype))
            expected.to_netcdf(tmp_path / "data.nc")
            result = xd.open(tmp_path / "data.nc")
            assert result.equals(expected)


def array_identical(x, y):
    return (
        x.shape == y.shape
        and x.dtype == y.dtype
        and np.array_equal(np.asarray(x), np.asarray(y))
    )


@pytest.fixture(scope="module")
def shared_path(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("virtual")
    yield tmp_path


@pytest.fixture(scope="module")
def sources_from_data(shared_path):
    shape = (10, 3)
    data = np.arange(np.prod(shape)).reshape(*shape)
    chunks = np.split(data, 5, axis=0)
    sources = []
    for index, chunk in enumerate(chunks, start=1):
        with h5py.File(shared_path / f"{index}.h5", "w") as file:
            file.create_dataset("data", chunk.shape, chunk.dtype, chunk)
            source = VirtualSource(file["data"])
        sources.append(source)
    yield sources, data


@pytest.fixture(scope="module")
def layout_from_data(sources_from_data):
    sources, data = sources_from_data
    layout = VirtualLayout(data.shape, data.dtype)
    index = 0
    for source in sources:
        layout[index : index + source.shape[0]] = source
        index += source.shape[0]
    yield layout, data


class TestVirtualStack:
    def test_init(self, sources_from_data):
        # empty
        stack = VirtualStack()
        assert stack.sources == []
        assert stack.empty
        assert stack.shape == ()
        with pytest.raises(AttributeError, match="no dtype"):
            _ = stack.dtype
        assert stack.ndim == 0
        assert stack.size == 0
        assert stack.nbytes == 0
        # axis=0
        sources, data = sources_from_data
        stack = VirtualStack(sources, axis=0)
        assert stack.sources == sources
        assert not stack.empty
        assert stack.shape == data.shape
        assert stack.dtype == data.dtype
        assert stack.ndim == data.ndim
        assert stack.size == data.size
        assert stack.nbytes == data.nbytes
        stack = VirtualStack([sources[0][1:-1], *sources[1:]], axis=0)
        assert stack.shape[0] == data.shape[0] - 2
        with pytest.raises(ValueError, match="must share the same shape"):
            stack = VirtualStack([sources[0][:, 1:-1], *sources[1:]], axis=0)
        with pytest.raises(TypeError, match="only `VirtualSource`"):
            stack = VirtualStack([np.asarray(sources[0]), *sources[1:]], axis=0)
        # axis=1
        stack = VirtualStack(sources, axis=1)
        assert stack.shape == data.reshape(sources[0].shape[0], -1).shape
        stack = VirtualStack([sources[0][:, 1:-1], *sources[1:]], axis=1)
        assert stack.shape[1] == data.reshape(sources[0].shape[0], -1).shape[1] - 2
        with pytest.raises(ValueError, match="must share the same shape"):
            stack = VirtualStack([sources[0][1:-1], *sources[1:]], axis=1)

    def test_array(self, sources_from_data):
        sources, data = sources_from_data
        stack = VirtualStack(sources)
        assert array_identical(stack, data)
        stack = VirtualStack(sources, axis=1)
        transposed = np.concatenate(np.split(data, 5), axis=1)
        assert array_identical(stack, transposed)
        stack = VirtualStack()
        with pytest.raises(ValueError, match="no sources"):
            np.asarray(stack)

    def test_append(self, sources_from_data):
        sources, data = sources_from_data
        stack = VirtualStack()
        for source in sources:
            stack.append(source)
        assert array_identical(stack, data)
        with pytest.raises(TypeError):
            stack.append(np.array(0))
        with pytest.raises(ValueError):
            stack.append(source[:, 1:-1])
        stack = VirtualStack(axis=1)
        for source in sources:
            stack.append(source)
        transposed = np.concatenate(np.split(data, 5), axis=1)
        assert array_identical(stack, transposed)
        with pytest.raises(TypeError):
            stack.append([source])

    def test_extend(self, sources_from_data):
        sources, data = sources_from_data
        stack = VirtualStack()
        stack.extend(sources)
        assert array_identical(stack, data)
        with pytest.raises(TypeError, match="must be a list"):
            stack.extend(sources[0])

    def test_getitem(self, sources_from_data):
        sources, data = sources_from_data
        stack = VirtualStack(sources)
        assert array_identical(stack[:, 1:-1], data[:, 1:-1])
        assert array_identical(stack[1:-1, 1:-1], data[1:-1, 1:-1])
        assert array_identical(stack[:1, 1:-1], data[:1, 1:-1])
        assert array_identical(stack[1:2, 1:-2], data[1:2, 1:-2])
        assert array_identical(stack[5, 1:-2], data[5, 1:-2])
        assert array_identical(stack[5, 2], data[5, 2])
        assert array_identical(stack[-1, -1], data[-1, -1])
        assert array_identical(stack[0], data[0])
        with pytest.raises(IndexError, match="is out of bounds"):
            stack[10]
        with pytest.raises(IndexError, match="is out of bounds"):
            stack[:, 3]
        with pytest.raises(IndexError, match="is out of bounds"):
            stack[-11]
        with pytest.raises(IndexError, match="is out of bounds"):
            stack[:, -4]

    def test_getitem_slice_boundaries(self, sources_from_data):
        # every start/stop, including those landing on source boundaries (#97)
        sources, data = sources_from_data
        stack = VirtualStack(sources)
        n = data.shape[0]
        for start in range(-n - 1, n + 2):
            for stop in range(-n - 1, n + 2):
                sliced = stack[start:stop]
                expected = data[start:stop]
                assert sliced.shape == expected.shape
                assert array_identical(sliced, expected)
                if expected.size:
                    assert all(source.shape[0] > 0 for source in sliced.sources)

    def test_getitem_boundary_many_sources(self, tmp_path):
        # HDF5 >= 2.0 indexes many mappings in an r-tree that rejects empty ones
        data = np.arange(120).reshape(60, 2)
        sources = []
        for index, chunk in enumerate(np.split(data, 60)):
            with h5py.File(tmp_path / f"{index}.h5", "w") as file:
                sources.append(VirtualSource(file.create_dataset("data", data=chunk)))
        stack = VirtualStack(sources)
        assert array_identical(stack[:59], data[:59])
        empty = VirtualStack([sources[0], sources[1][:0], *sources[2:]])
        assert array_identical(empty, data[np.arange(60) != 1])

    def test_to_dataset(self, sources_from_data, shared_path):
        sources, data = sources_from_data
        stack = VirtualStack(sources)
        with h5py.File(shared_path / "vds.h5", "w") as file:
            stack.to_dataset(file, "data")
            source = VirtualSource(file["data"])
        assert array_identical(source, data)
        with h5py.File(shared_path / "vds.h5", "w") as file:
            stack[1:-1, 1:-1].to_dataset(file, "data")
            source = VirtualSource(file["data"])
        assert array_identical(source, data[1:-1, 1:-1])


class TestVirtualLayout:
    def test_init(self, layout_from_data):
        layout, data = layout_from_data
        assert layout.shape == data.shape
        assert layout.dtype == data.dtype
        assert layout.ndim == data.ndim
        assert layout.size == data.size
        assert layout.nbytes == data.nbytes
        layout = VirtualLayout((0,), np.float64)
        assert layout.empty

    def test_to_dataset(self, layout_from_data, shared_path):
        layout, data = layout_from_data
        with h5py.File(shared_path / "vds.h5", "w") as file:
            layout.to_dataset(file, "data")
            source = VirtualSource(file["data"])
        assert array_identical(source, data)

    def test_array(self, layout_from_data):
        layout, data = layout_from_data
        assert array_identical(layout, data)

    def test_sel(self, layout_from_data):
        layout, data = layout_from_data
        assert array_identical(layout[0][1:-1][::2], data[0][1:-1][::2])
        with pytest.raises(NotImplementedError, match="cannot link VirtualSources"):
            layout[0][1:-1][::2] = ...


class TestVirtualSource:
    def test_init(self, shared_path):
        shape = (2, 3, 5)
        data = np.arange(np.prod(shape)).reshape(*shape)
        with h5py.File(shared_path / "source.h5", "w") as file:
            file.create_dataset("data", data.shape, data.dtype, data)
        with h5py.File(shared_path / "source.h5") as file:
            source = VirtualSource(file["data"])
        assert source.shape == data.shape
        assert source.dtype == data.dtype
        assert source.ndim == data.ndim
        assert source.size == data.size
        assert source.nbytes == data.nbytes
        source = VirtualSource("path.h5", "name", (0,), np.float64)
        assert source.empty

    def test_to_dataset(self, shared_path):
        with h5py.File(shared_path / "source.h5") as file:
            source = VirtualSource(file["data"])
            data = file["data"][...]
        assert array_identical(source, data)

    def test_array(self, shared_path):
        with h5py.File(shared_path / "source.h5") as file:
            source = VirtualSource(file["data"])
            data = file["data"][...]
        assert array_identical(source, data)

    def test_sel(self, shared_path):
        with h5py.File(shared_path / "source.h5") as file:
            source = VirtualSource(file["data"])
            data = file["data"][...]
        source = source[0][1:-1, ::2][:, :-1]
        data = data[0][1:-1, ::2][:, :-1]
        assert array_identical(source, data)


class TestSelection:
    def test_init(self):
        shape = (2, 3, 5)
        sel = Selection(shape)
        assert sel._shape == shape
        for size, selector in zip(shape, sel._selectors):
            assert isinstance(selector, SliceSelector)
            assert selector._range == range(size)
        assert sel._whole

    def test_usecases(self):
        arr = np.arange(2 * 3 * 5).reshape(2, 3, 5)
        sel = Selection(arr.shape)

        expected = arr[0][:, 1:-1][::2]
        sub = sel[0][:, 1:-1][::2]
        slc = sub.get_indexer()
        assert array_identical(arr[slc], expected)
        assert sub.shape == expected.shape
        assert sub.ndim == expected.ndim

        expected = arr[:][1:0][:, 1]
        sub = sel[:][1:0][:, 1]
        slc = sub.get_indexer()
        assert array_identical(arr[slc], expected)
        assert sub.shape == expected.shape
        assert sub.ndim == expected.ndim

    def test_raises_to_many_indexers(self):
        arr = np.arange(2 * 3 * 5).reshape(2, 3, 5)
        sel = Selection(arr.shape)
        with pytest.raises(IndexError, match="too many indices for selection"):
            sel[:, :, :, :]


class TestSelectors:
    def test(self):
        sel = Selectors([1, 2, 3])
        sel[2] = 3
        with pytest.raises(IndexError, match="too many indices for selection"):
            sel[3]


class TestSingleSelector:
    def test_init(self):
        sel = SingleSelector(0)
        assert sel._index == 0

    def test_get_indexer(self):
        sel = SingleSelector(0)
        assert sel.get_indexer() == 0


class TestSliceSelector:
    def test_init(self):
        sel = SliceSelector(3)
        assert sel._range == range(3)

    def test_getitem_int(self):
        sel = SliceSelector(3)
        assert isinstance(sel[0], SingleSelector)
        with pytest.raises(IndexError):
            sel[-4]
        assert sel[-3]._index == 0
        assert sel[-2]._index == 1
        assert sel[-1]._index == 2
        assert sel[0]._index == 0
        assert sel[1]._index == 1
        assert sel[2]._index == 2
        with pytest.raises(IndexError):
            sel[3]

    def test_getitem_slice(self):
        sel = SliceSelector(5)
        assert isinstance(sel[0:1], SliceSelector)
        assert sel[:]._range == range(5)
        assert sel[0:1]._range == range(1)
        assert sel[1:0]._range == range(1, 0)
        assert sel._range == range(5)
        sel = sel[1:-1]
        assert sel._range == range(1, 4)
        assert sel[0]._index == 1
        assert sel[-1]._index == 3
        sel = sel[::2]
        assert sel._range == range(1, 4, 2)
        assert sel[0]._index == 1
        assert sel[-1]._index == 3

    def test_get_indexer(self):
        sel = SliceSelector(5)
        assert sel.get_indexer() == slice(0, 5, 1)
        assert sel[:].get_indexer() == slice(0, 5, 1)
        assert sel[0:0].get_indexer() == slice(None, 0, None)
        assert sel[1:0].get_indexer() == slice(None, 0, None)
        assert sel[0:1].get_indexer() == slice(0, 1, 1)
        assert sel[::2].get_indexer() == slice(0, 5, 2)
        assert sel[:-1].get_indexer() == slice(0, 4, 1)
        assert sel[-1:].get_indexer() == slice(4, 5, 1)
        arr = [0, 1, 2, 3, 4]
        assert arr[:] == arr[sel[:].get_indexer()]
        assert arr[0:0] == arr[sel[0:0].get_indexer()]
        assert arr[1:0] == arr[sel[1:0].get_indexer()]
        assert arr[:1] == arr[sel[:1].get_indexer()]
        assert arr[1:] == arr[sel[1:].get_indexer()]
        assert arr[1:4:2] == arr[sel[1:4:2].get_indexer()]
        assert arr[1:-1] == arr[sel[1:-1].get_indexer()]
        assert arr[1:-1][1:-1] == arr[sel[1:-1][1:-1].get_indexer()]
        assert arr[1:-1][::2] == arr[sel[1:-1][::2].get_indexer()]


class TestVirtualArrayAbstract:
    def test_cannot_instantiate(self):
        with pytest.raises(TypeError, match="abstract"):
            VirtualArray()

    def test_to_dataset_stub(self):
        with pytest.raises(NotImplementedError):
            VirtualArray.to_dataset(None, None, None)


class TestVirtualStackExtra:
    def _make_stack(self, tmp_path):
        data = np.arange(20).reshape(10, 2)
        sources = []
        for i, chunk in enumerate(np.split(data, 2, axis=0)):
            with h5py.File(tmp_path / f"s{i}.h5", "w") as f:
                f.create_dataset("d", data=chunk)
                sources.append(VirtualSource(f["d"]))
        return VirtualStack(sources, axis=0)

    def test_axis_property(self, tmp_path):
        stack = self._make_stack(tmp_path)
        assert isinstance(stack, VirtualStack)
        assert stack.axis == 0

    def test_getitem_non_stack_axis(self, tmp_path):
        stack = self._make_stack(tmp_path)
        result = stack[:, 0:1]
        assert isinstance(result, VirtualStack)

    def test_check_dtype_mismatch(self, tmp_path):
        path = tmp_path / "x.nc"
        da_f32 = xd.DataArray(np.ones((10, 5), dtype=np.float32), dims=("a", "b"))
        da_f64 = xd.DataArray(np.ones((10, 5), dtype=np.float64), dims=("a", "b"))
        da_f32.to_netcdf(path)
        with h5py.File(path, "r") as f:
            src_f32 = VirtualSource(f["__values__"])
        da_f64.to_netcdf(path)
        with h5py.File(path, "r") as f:
            src_f64 = VirtualSource(f["__values__"])
        stack = VirtualStack([src_f32], axis=0)
        with pytest.raises(ValueError, match="dtype"):
            stack.append(src_f64)


class TestVirtualLayoutExtra:
    def test_array_with_dtype(self, tmp_path):
        da = xd.testing.dummy()
        da.to_netcdf(tmp_path / "c.nc")
        da2 = xd.open(tmp_path / "c.nc")
        layout = da2.data._to_layout()
        result = np.asarray(layout, dtype=np.float32)
        assert result.dtype == np.float32

    def test_setitem_with_virtual_source(self, tmp_path):
        da = xd.testing.dummy()
        da.to_netcdf(tmp_path / "d.nc")
        with h5py.File(tmp_path / "d.nc", "r") as f:
            src = VirtualSource(f["__values__"])
        layout = VirtualLayout(src.shape, src.dtype)
        layout[...] = src
        assert True

    def test_to_dataset_integer_dtype(self, tmp_path):
        da = xd.DataArray(np.ones((5, 3), dtype=np.int16), dims=("a", "b"))
        da.to_netcdf(tmp_path / "e.nc")
        da2 = xd.open(tmp_path / "e.nc")
        layout = da2.data._to_layout()
        assert np.issubdtype(layout.dtype, np.integer)
        with h5py.File(tmp_path / "out.h5", "w") as f:
            layout.to_dataset(f, "test")

    def test_to_dataset_complex_dtype(self, tmp_path):
        da = xd.DataArray(np.ones((5, 3), dtype=np.complex128), dims=("a", "b"))
        da.to_netcdf(tmp_path / "f.nc")
        da2 = xd.open(tmp_path / "f.nc")
        layout = da2.data._to_layout()
        with h5py.File(tmp_path / "out2.h5", "w") as f:
            layout.to_dataset(f, "test")


class TestSliceSelectorStopNegative:
    def test_get_indexer_stop_negative(self):
        sel = SliceSelector(5)
        sel._range = range(1, -2, -1)
        idx = sel.get_indexer()
        assert idx.stop is None


class TestToHuman:
    def test_small(self):
        assert _to_human(500) == "500.0B"

    def test_kb(self):
        assert _to_human(2 * 1024) == "2.0KB"

    def test_mb(self):
        assert _to_human(2 * 1024 * 1024) == "2.0MB"

    def test_gb(self):
        assert _to_human(2 * 1024**3) == "2.0GB"

    def test_tb(self):
        assert _to_human(2 * 1024**4) == "2.0TB"


class TestVirtualStackGetitemElse:
    def test_getitem_axis_beyond_indexers(self, tmp_path):
        # VirtualStack with axis=1; indexing with a single key (not covering axis)
        # triggers the else branch at line 173: sources=[source[(0,)] for source ...]
        data = np.arange(20).reshape(2, 10)
        sources = []
        for i, chunk in enumerate(np.split(data, 2, axis=1)):
            fname = tmp_path / f"t{i}.h5"
            with h5py.File(fname, "w") as f:
                f.create_dataset("d", data=chunk)
            with h5py.File(fname, "r") as f:
                sources.append(VirtualSource(f["d"]))
        stack = VirtualStack(sources, axis=1)
        result = stack[0]
        assert isinstance(result, VirtualStack)


class TestVirtualLayoutSetitemNonSource:
    def test_setitem_with_h5py_virtual_source(self, tmp_path):
        # Passing an h5py.VirtualSource (not xdas.VirtualSource) exercises the False
        # branch of `if isinstance(value, VirtualSource)` at line 354->356.
        src_path = tmp_path / "src.h5"
        data = np.ones((5, 3))
        with h5py.File(src_path, "w") as f:
            f.create_dataset("d", data=data)
        h5_src = h5py.VirtualSource(str(src_path), "d", shape=data.shape)
        layout = VirtualLayout(data.shape, data.dtype)
        layout[...] = h5_src
        out_path = tmp_path / "out.h5"
        with h5py.File(out_path, "w") as f:
            layout.to_dataset(f, "result")


class TestVirtualLayoutToDatasetOtherDtype:
    def test_fillvalue_none_for_bool_dtype(self, tmp_path):
        # Boolean dtype triggers the else branch (fillvalue = None) in to_dataset.
        src_path = tmp_path / "bool_src.h5"
        data = np.ones((5, 3), dtype=bool)
        with h5py.File(src_path, "w") as f:
            f.create_dataset("d", data=data)
        h5_src = h5py.VirtualSource(str(src_path), "d", shape=data.shape)
        layout = VirtualLayout(data.shape, data.dtype)
        layout[...] = h5_src
        out_path = tmp_path / "bool_out.h5"
        with h5py.File(out_path, "w") as f:
            layout.to_dataset(f, "result")

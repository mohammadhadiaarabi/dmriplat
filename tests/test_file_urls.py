from pathlib import PurePosixPath, PureWindowsPath

from dmriplat.gui.server import file_url, path_from_url


def test_windows_paths_round_trip():
    u = file_url(PureWindowsPath(r"C:\Users\moham\dmriplat_workspace\subjects\sub-01\QA_report.html"))
    assert u == "/files/C%3A/Users/moham/dmriplat_workspace/subjects/sub-01/QA_report.html"   # same as the app's fileUrl()
    import urllib.parse
    parts = [urllib.parse.unquote(x) for x in u.split("/")[2:]]   # as the server decodes it
    assert str(path_from_url(parts)).replace("\\", "/") == "C:/Users/moham/dmriplat_workspace/subjects/sub-01/QA_report.html"


def test_posix_paths_round_trip_and_quoting():
    u = file_url(PurePosixPath("/Users/a b/data #1/x.nii.gz"))
    assert u == "/files/Users/a%20b/data%20%231/x.nii.gz"
    import urllib.parse
    parts = [urllib.parse.unquote(x) for x in u.split("/")[2:]]
    assert path_from_url(parts).as_posix() == "/Users/a b/data #1/x.nii.gz"   # str() would use backslashes on Windows

"""Executable that tests the app as a blackbox."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import asyncio
import json
import os
import pathlib
import shutil
import threading
import typing
import unittest
from os import path as ospath

from aid_in.libs.gan.modelers import _helpers

# - Private attributes
# -- Aliases

_copytree = shutil.copytree
_create_subprocess_shell = asyncio.create_subprocess_shell
_exists = ospath.exists
_IO = typing.IO
_isdir = ospath.isdir
_isfile = ospath.isfile
_join = ospath.join
_jsondump = json.dump
_jsonload = json.load
_listdir = os.listdir
_makedirs = os.makedirs
_NoneType = type(None)
_Path = pathlib.Path
_PIPE = asyncio.subprocess.PIPE
_remove = os.remove
_rmtree = shutil.rmtree
_run = asyncio.run
_TestCase = unittest.TestCase
_Thread = threading.Thread

# -- End of aliases

_timeout = float(60)

_tests_path = str(_Path(__file__).parent)
_repo_path = str(_Path(_tests_path).parent.parent.parent)
_test_data_path = _join(_repo_path, ".aid_in_test_data", "gan")

_default_configs_path = _join(_repo_path, "aid_in_default_configs")
_default_test_data_path = _join(_default_configs_path, "test_data", "gan")

_app_data_path = _join(_repo_path, ".aid_in_appdata")

_log_loc = _join(_test_data_path, "log.txt")
_model_path = _join(_test_data_path, "test_model")
_dataset_path = _join(_test_data_path, "test_dataset")
_export_path = _join(_test_data_path, "test_export")

_default_model_path = _join(_default_test_data_path, "test_model")
_default_dataset_path = _join(_default_test_data_path, "test_dataset")

_train_status_loc = _join(_app_data_path, "gan_train_status.json")
_generate_status_loc = _join(_app_data_path, "gan_generate_status.json")
_export_status_loc = _join(_app_data_path, "gan_export_status.json")

_train_status_backup_loc = _join(_test_data_path, "gan_train_status_backup.json")
_generate_status_backup_loc = _join(_test_data_path, "gan_generate_status_backup.json")
_export_status_backup_loc = _join(_test_data_path, "gan_export_status.json")


def _fix_newline_format(instr):
    """Fix the newline format."""
    instr = str(instr)

    result = instr
    result = result.replace("\r\n", "\n")
    result = result.replace("\r", "\n")
    return result


async def _async_run_cmd(cmd, instr=""):
    """Async the run command."""
    cmd = str(cmd)
    instr = str(instr)

    subproc = await _create_subprocess_shell(cmd=cmd, stdin=_PIPE, stdout=_PIPE, stderr=_PIPE)
    inbytes = instr.encode("utf-8", "replace")
    out, err = await subproc.communicate(inbytes)
    exit_code = await subproc.wait()

    out = out.decode("utf-8", "replace")
    out = _fix_newline_format(out)
    err = err.decode("utf-8", "replace")
    err = _fix_newline_format(err)
    result = exit_code, out, err
    return result


def _run_cmd(cmd, instr=""):
    """Run the command."""
    cmd = str(cmd)
    instr = str(instr)

    result = _run(_async_run_cmd(cmd, instr))
    return result


def _load_json(from_file):
    """Loads the data from a JSON file to an object and returns the object.

    Args:
        from_file: the JSON file location

    Returns:
        result: the object
    """

    # Part of LYC-PythonUtils
    # Copyright 2022 Yucheng Liu. GNU GPL3 license.
    # GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt

    from_file = str(from_file)

    file = open(from_file, "r")
    obj = _jsonload(file)
    file.close()

    if isinstance(obj, dict):
        result = dict(obj)
    elif isinstance(obj, list):
        result = list(obj)
    elif isinstance(obj, str):
        result = str(obj)
    elif isinstance(obj, bool):
        result = bool(obj)
    elif isinstance(obj, int):
        result = int(obj)
    elif isinstance(obj, float):
        result = float(obj)
    elif isinstance(obj, _NoneType):
        result = None
    else:
        result = None
    # end if

    return result


def _save_json(from_obj, to_file):
    """Saves the data from an object to a JSON file.

    Args:
        from_obj: the object
        to_file: the JSON file location
    """

    # Part of LYC-PythonUtils
    # Copyright 2022 Yucheng Liu. GNU GPL3 license.
    # GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt

    if isinstance(from_obj, dict):
        from_obj = dict(from_obj)
    elif isinstance(from_obj, list):
        from_obj = list(from_obj)
    elif isinstance(from_obj, str):
        from_obj = str(from_obj)
    elif isinstance(from_obj, bool):
        from_obj = bool(from_obj)
    elif isinstance(from_obj, int):
        from_obj = int(from_obj)
    elif isinstance(from_obj, float):
        from_obj = float(from_obj)
    elif isinstance(from_obj, _NoneType):
        from_obj = None
    else:
        from_obj = None
    # end if

    to_file = str(to_file)

    file = open(to_file, "w+")
    _jsondump(from_obj, file, indent=4)
    file.close()


class _FuncThread(_Thread):
    """Functional thread."""

    # Part of LYC-PythonUtils
    # Copyright 2022 Yucheng Liu. GNU GPL3 license.
    # GNU GPL3 license copy: https://www.gnu.org/licenses/gpl-3.0.txt

    def __init__(self, group=None, target=None, name=None, args=(), kwargs={}, *, daemon=None):
        """Initialize the instance with the given arguments.

        Args:
            group: Group.
            target: Target.
            name: Name.
            args: Arguments
            kwargs: Keyword arguments.
            *: Positional-keyword and keyword-only arguments separator.
            daemon: Daemon thread switch.
        """
        super().__init__(
            group=group,
            target=target,
            name=name,
            args=args,
            kwargs=kwargs,
            daemon=daemon,
        )
        self._target = target
        self._args = args
        self._kwargs = kwargs
        self._result = None

    def run(self):
        """Runs the thread."""
        # Adopted from CPython standard library threading source code
        # Ref: https://github.com/python/cpython/blob/main/Lib/threading.py
        try:
            if self._target is not None:
                self._result = self._target(*self._args, **self._kwargs)
        finally:
            # Avoid reference cycles
            del self._target
            del self._args
            del self._kwargs

    def join(self, timeout=None):
        """Joins the thread.

        Args:
            timeout: Timeout length in seconds.

        Returns:
            self._result: Result. Return value.
        """
        super().join(timeout=timeout)
        return self._result


class _TestCmd(_TestCase):
    """Represent a TestCmd class."""

    def __init__(self, methodName=""):
        """Initialize the instance with the given arguments.

        Args:
            methodName: Method name.
        """
        super().__init__(methodName=methodName)
        self._log: _IO = None

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        _makedirs(_test_data_path, exist_ok=True)
        self._log = open(_log_loc, "a+")

        start_info = str("\n- Test case {}\n\n").format(type(self).__name__)
        self._log.write(start_info)

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        end_info = str("\n- End of test case {}\n\n").format(type(self).__name__)
        self._log.write(end_info)

        self._log.flush()
        self._log.close()

    def _logstr(self, str_to_log):
        """Logstr the operation."""
        str_to_log = str(str_to_log)

        if self._log is not None:
            self._log.write(str_to_log)

    def _log_method_start(self, method_name):
        """Log the method start."""
        method_name = str(method_name)

        info = "-- Test method {}\n".format(method_name)
        self._logstr(info)

    def _log_method_end(self, method_name):
        """Log the method end."""
        method_name = str(method_name)

        info = "-- End of test method {}\n".format(method_name)
        self._logstr(info)

    def _log_cmdout_start(self, cmd, stream_name):
        """Log the cmdout start."""
        cmd = str(cmd)
        stream_name = str(stream_name)

        info = '--- "{}" {}\n'.format(cmd, stream_name)
        self._logstr(info)

    def _log_cmdout_end(self, cmd, stream_name):
        """Log the cmdout end."""
        cmd = str(cmd)
        stream_name = str(stream_name)

        info = '--- End of "{}" {}\n'.format(cmd, stream_name)
        self._logstr(info)

    def _log_cmdout(self, cmd, stream_name, out):
        """Log the cmdout."""
        cmd = str(cmd)
        stream_name = str(stream_name)
        out = str(out)

        self._log_cmdout_start(cmd, stream_name)

        out_info = "{}\n".format(out)
        self._logstr(out_info)

        self._log_cmdout_end(cmd, stream_name)

    def _backup_app_data(self):
        """Back up the app data."""
        orig_locs = [_train_status_loc, _generate_status_loc, _export_status_loc]

        backup_locs = [
            _train_status_backup_loc,
            _generate_status_backup_loc,
            _export_status_backup_loc,
        ]

        orig_len = len(orig_locs)
        backup_len = len(backup_locs)
        assert orig_len == backup_len

        for idx in range(orig_len):
            orig_loc = orig_locs[idx]
            backup_loc = backup_locs[idx]
            status = _load_json(orig_loc)
            _save_json(status, backup_loc)
        # end for

    def _restore_app_data(self):
        """Restore the app data."""
        backup_locs = [
            _train_status_backup_loc,
            _generate_status_backup_loc,
            _export_status_backup_loc,
        ]

        orig_locs = [_train_status_loc, _generate_status_loc, _export_status_loc]

        backup_len = len(backup_locs)
        orig_len = len(orig_locs)
        assert backup_len == orig_len

        for idx in range(backup_len):
            backup_loc = backup_locs[idx]
            orig_loc = orig_locs[idx]
            status = _load_json(backup_loc)
            _save_json(status, orig_loc)

            if _exists(backup_loc):
                _remove(backup_loc)
        # end for


class _TestSimpleCmd(_TestCmd):
    """Represent a TestSimpleCmd class."""

    def _test_cmd_norm(self, cmd, instr=""):
        """Test the command normalize."""
        cmd = str(cmd)
        instr = str(instr)

        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)


# - End of private attributes
# - Public attributes


class TestGAN(_TestSimpleCmd):
    """Tests for the "aid-in gan" command."""

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANHelp(_TestSimpleCmd):
    """Tests for the "aid-in gan help" command."""

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan help"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANStatus(_TestSimpleCmd):
    """Tests for the "aid-in gan status" command."""

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan status"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANReset(_TestSimpleCmd):
    """Tests for the "aid-in gan reset" command."""

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        self._backup_app_data()

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        self._restore_app_data()

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan reset"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANWelcome(_TestSimpleCmd):
    """Tests for the "aid-in gan welcome" command."""

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan welcome"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANInfo(_TestSimpleCmd):
    """Tests for the "aid-in gan info" command."""

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        cmd = "aid-in gan info"
        instr = ""
        self._log_method_start(method_name)
        self._test_cmd_norm(cmd, instr)
        self._log_method_end(method_name)


class TestGANCreate(_TestCmd):
    """Tests for the "aid-in gan create" command."""

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        _rmtree(_model_path, ignore_errors=True)

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        _rmtree(_model_path, ignore_errors=True)

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        cmd = "aid-in gan create {}".format(_model_path)
        instr = ""
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        format_incorrect_info = "model format incorrect"

        isdir = _isdir(_model_path)
        fail_msg = "{} is not a directory; {}".format(_model_path, format_incorrect_info)
        self.assertTrue(isdir, fail_msg)

        model_fnames = [
            "coords_config.json",
            "discriminator_struct.py",
            "format_config.json",
            "generator_struct.py",
            "modelers_config.json",
        ]
        contents = _listdir(_model_path)
        for fname in model_fnames:
            exists = fname in contents
            fail_msg = "{} is not in {}; {}".format(fname, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(_model_path, fname)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)

        self._log_method_end(method_name)


class TestGANModel(_TestCmd):
    """Tests for the "aid-in gan model" command."""

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        _rmtree(_model_path, ignore_errors=True)
        _copytree(_default_model_path, _model_path, dirs_exist_ok=True)
        self._backup_app_data()

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        _rmtree(_model_path, ignore_errors=True)
        self._restore_app_data()

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        cmd = "aid-in gan model {}".format(_model_path)
        instr = ""
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        status_locs = [_train_status_loc, _generate_status_loc, _export_status_loc]

        for loc in status_locs:
            status = _load_json(loc)
            key = "model_path"
            val = status[key]
            val = str(val)
            path_correct = val == _model_path
            fail_msg = f"Config {loc} key {key} has value {val} but not the expected {_model_path}"
            self.assertTrue(path_correct, fail_msg)
        # end for

        self._log_method_end(method_name)


class TestGANDataset(_TestCmd):
    """Tests for the "aid-in gan dataset" command."""

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        _rmtree(_dataset_path, ignore_errors=True)
        _copytree(_default_dataset_path, _dataset_path, dirs_exist_ok=True)
        self._backup_app_data()

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        _rmtree(_dataset_path, ignore_errors=True)
        self._restore_app_data()

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        cmd = "aid-in gan dataset {}".format(_dataset_path)
        instr = ""
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        status = _load_json(_train_status_loc)
        key = "dataset_path"
        value = status[key]
        value = str(value)
        path_correct = value == _dataset_path
        fail_msg = "Config {} key {} has value {} but not the expected {}".format(
            _train_status_loc, key, value, _dataset_path
        )
        self.assertTrue(path_correct, fail_msg)

        self._log_method_end(method_name)


class TestGANTrain(_TestCmd):
    """Tests for the "aid-in gan train" command."""

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        self._backup_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)
        _copytree(_default_dataset_path, _dataset_path)
        _copytree(_default_model_path, _model_path)

        train_status = _load_json(_train_status_loc)
        train_status["dataset_path"] = _dataset_path
        train_status["model_path"] = _model_path
        _save_json(train_status, _train_status_loc)

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        self._restore_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        cmd = "aid-in gan train"
        instr = "\n"
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        format_incorrect_info = "training saves and results format incorrect"

        isdir = _isdir(_model_path)
        fail_msg = "{} is not a directory; {}".format(_model_path, format_incorrect_info)
        self.assertTrue(isdir, fail_msg)

        dir_names = ["Training-Results", "model_saves"]

        file_names = [
            "coords_config.json",
            "discriminator_struct.py",
            "format_config.json",
            "generator_struct.py",
            "log.txt",
            "modelers_config.json",
        ]

        model_saves_file_names = [
            "discriminator_state_curr.pt.zip",
            "discriminator_optim_curr.pt.zip",
            "discriminator_coords_curr.pt.zip",
            "generator_state_curr.pt.zip",
            "generator_optim_curr.pt.zip",
            "generator_coords_curr.pt.zip",
        ]

        model_saves_absent_names = [
            "discriminator_optim.pt",
            "generator_optim.pt",
        ]

        contents = _listdir(_model_path)

        for name in dir_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            path = _join(_model_path, name)
            isdir = _isdir(path)
            fail_msg = "{} is not a directory; {}".format(path, format_incorrect_info)
            self.assertTrue(isdir, fail_msg)

        for name in file_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(_model_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)

        model_saves_path = _join(_model_path, "model_saves")
        model_saves_contents = _listdir(model_saves_path)

        for name in model_saves_file_names:
            exists = name in model_saves_contents
            fail_msg = "{} is not in {}; {}".format(name, model_saves_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(model_saves_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)
        # end for

        for model_name in ["discriminator", "generator"]:
            state_loc = _join(model_saves_path, f"{model_name}_state_curr.pt.zip")
            optim_loc = _join(model_saves_path, f"{model_name}_optim_curr.pt.zip")
            coords_loc = _join(model_saves_path, f"{model_name}_coords_curr.pt.zip")

            state = _helpers.load_torch_file(state_loc, map_location="cpu", weights_only=True)
            fail_msg = "{} state is invalid; {}".format(state_loc, format_incorrect_info)
            self.assertIsInstance(state, dict, fail_msg)
            self.assertGreater(len(state), 0, fail_msg)

            optimizer_state = _helpers.load_torch_file(optim_loc, map_location="cpu", weights_only=True)
            fail_msg = "{} optimizer state is invalid; {}".format(optim_loc, format_incorrect_info)
            self.assertIn("state", optimizer_state, fail_msg)
            self.assertIn("param_groups", optimizer_state, fail_msg)

            training_state, _epoch_number = _helpers.load_coords_state(coords_loc)
            fail_msg = "{} coordinator state is invalid; {}".format(coords_loc, format_incorrect_info)
            self.assertIsInstance(training_state, dict, fail_msg)
            self.assertIn("losses", training_state, fail_msg)
            self.assertIn("loops", training_state, fail_msg)
            self.assertIn("completed_epoch_count", training_state, fail_msg)
        # end for

        for name in model_saves_absent_names:
            fail_msg = "{} must not exist in {}; {}".format(name, model_saves_path, format_incorrect_info)
            self.assertFalse(_exists(_join(model_saves_path, name)), fail_msg)
        # end for

        self._log_method_end(method_name)


class TestGANGenerate(_TestCmd):
    """Tests for the "aid-in gan generate" command.

    NOTE: Relies on the correctly working "aid-in gan train" command.
    NOTE: If "aid-in gan train" works incorrectly, the testing result is undefined.
    """

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        self._backup_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)
        _copytree(_default_dataset_path, _dataset_path)
        _copytree(_default_model_path, _model_path)

        _train_status = _load_json(_train_status_loc)
        _train_status["dataset_path"] = _dataset_path
        _train_status["model_path"] = _model_path
        _save_json(_train_status, _train_status_loc)

        _generate_status = _load_json(_generate_status_loc)
        _generate_status["model_path"] = _model_path
        _save_json(_generate_status, _generate_status_loc)

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        self._restore_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        # Run "aid-in gan train" first

        cmd = "aid-in gan train"
        instr = "\n"
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        # Run "aid-in gan generate" after running "aid-in gan train"

        cmd = "aid-in gan generate"
        instr = "\n"
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        # Test "aid-in gan generate" results"

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        format_incorrect_info = "Generation results format incorrect"

        isdir = _isdir(_model_path)
        fail_msg = "{} is not a directory; {}".format(_model_path, format_incorrect_info)
        self.assertTrue(isdir, fail_msg)

        dir_names = ["Generation-Results", "model_saves"]

        file_names = [
            "coords_config.json",
            "discriminator_struct.py",
            "format_config.json",
            "generator_struct.py",
            "log.txt",
            "modelers_config.json",
        ]

        model_saves_file_names = [
            "discriminator_state_curr.pt.zip",
            "discriminator_optim_curr.pt.zip",
            "discriminator_coords_curr.pt.zip",
            "generator_state_curr.pt.zip",
            "generator_optim_curr.pt.zip",
            "generator_coords_curr.pt.zip",
        ]

        model_saves_absent_names = [
            "discriminator_optim.pt",
            "generator_optim.pt",
        ]

        contents = _listdir(_model_path)

        for name in dir_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            path = _join(_model_path, name)
            isdir = _isdir(path)
            fail_msg = "{} is not a directory; {}".format(path, format_incorrect_info)
            self.assertTrue(isdir, fail_msg)

        for name in file_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(_model_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)

        model_saves_path = _join(_model_path, "model_saves")
        model_saves_contents = _listdir(model_saves_path)

        for name in model_saves_file_names:
            exists = name in model_saves_contents
            fail_msg = "{} is not in {}; {}".format(name, model_saves_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(model_saves_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)
        # end for

        for model_name in ["discriminator", "generator"]:
            state_loc = _join(model_saves_path, f"{model_name}_state_curr.pt.zip")
            optim_loc = _join(model_saves_path, f"{model_name}_optim_curr.pt.zip")
            coords_loc = _join(model_saves_path, f"{model_name}_coords_curr.pt.zip")

            state = _helpers.load_torch_file(state_loc, map_location="cpu", weights_only=True)
            fail_msg = "{} state is invalid; {}".format(state_loc, format_incorrect_info)
            self.assertIsInstance(state, dict, fail_msg)
            self.assertGreater(len(state), 0, fail_msg)

            optimizer_state = _helpers.load_torch_file(optim_loc, map_location="cpu", weights_only=True)
            fail_msg = "{} optimizer state is invalid; {}".format(optim_loc, format_incorrect_info)
            self.assertIn("state", optimizer_state, fail_msg)
            self.assertIn("param_groups", optimizer_state, fail_msg)

            training_state, _epoch_number = _helpers.load_coords_state(coords_loc)
            fail_msg = "{} coordinator state is invalid; {}".format(coords_loc, format_incorrect_info)
            self.assertIsInstance(training_state, dict, fail_msg)
            self.assertIn("losses", training_state, fail_msg)
            self.assertIn("loops", training_state, fail_msg)
            self.assertIn("completed_epoch_count", training_state, fail_msg)
        # end for

        for name in model_saves_absent_names:
            fail_msg = "{} must not exist in {}; {}".format(name, model_saves_path, format_incorrect_info)
            self.assertFalse(_exists(_join(model_saves_path, name)), fail_msg)
        # end for

        self._log_method_end(method_name)


class TestGANExport(_TestCmd):
    """Tests for the "aid-in gan export ..." command.

    NOTE: Relies on the correctly working "aid-in gan train" command.
    NOTE: If "aid-in gan train" works incorrectly, the testing result is undefined.
    """

    def setUp(self):
        """Sets up before the tests."""
        super().setUp()
        self._backup_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)
        _rmtree(_export_path, ignore_errors=True)

        _copytree(_default_dataset_path, _dataset_path)
        _copytree(_default_model_path, _model_path)

        train_status = _load_json(_train_status_loc)
        train_status["dataset_path"] = _dataset_path
        train_status["model_path"] = _model_path
        _save_json(train_status, _train_status_loc)

        export_status = _load_json(_export_status_loc)
        export_status["model_path"] = _model_path
        _save_json(export_status, _export_status_loc)

    def tearDown(self):
        """Tears down after the tests."""
        super().tearDown()
        self._restore_app_data()

        _rmtree(_dataset_path, ignore_errors=True)
        _rmtree(_model_path, ignore_errors=True)
        _rmtree(_export_path, ignore_errors=True)

    def test_norm(self):
        """Tests the normal use case."""
        method_name = self.test_norm.__name__
        self._log_method_start(method_name)

        # Run "aid-in gan train" first

        cmd = "aid-in gan train"
        instr = "\n"
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        # Run "aid-in gan export ..." after running "aid-in gan train"

        cmd = f"aid-in gan export {_export_path}"
        instr = "\n"
        thread = _FuncThread(target=_run_cmd, args=[cmd, instr])
        thread.start()
        exit_code, out, err = thread.join(_timeout)
        timed_out = thread.is_alive()

        self._log_cmdout(cmd, "stdout", out)
        self._log_cmdout(cmd, "stderr", err)

        # Test "aid-in gan export ..." results"

        fail_msg = 'Running "{}" results in a timeout'.format(cmd)
        self.assertTrue(timed_out is False, fail_msg)

        fail_msg = 'Running "{}" results in an unexpected exit code: {}'.format(cmd, exit_code)
        self.assertTrue(exit_code == 0, fail_msg)

        format_incorrect_info = "Export format incorrect"

        isdir = _isdir(_export_path)
        fail_msg = "{} is not a directory; {}".format(_export_path, format_incorrect_info)
        self.assertTrue(isdir, fail_msg)

        dir_names = ["model_saves"]

        file_names = [
            "discriminator_config.json",
            "discriminator_struct.py",
            "format_config.json",
            "generator_config.json",
            "generator_preview.png",
            "generator_struct.py",
        ]

        model_saves_file_names = [
            "discriminator_state.onnx",
            "discriminator_state_script.pt",
            "generator_state.onnx",
            "generator_state_script.pt",
        ]

        contents = _listdir(_export_path)

        for name in dir_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _model_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            path = _join(_model_path, name)
            isdir = _isdir(path)
            fail_msg = "{} is not a directory; {}".format(path, format_incorrect_info)
            self.assertTrue(isdir, fail_msg)

        for name in file_names:
            exists = name in contents
            fail_msg = "{} is not in {}; {}".format(name, _export_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(_export_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)

        model_saves_path = _join(_export_path, "model_saves")
        model_saves_contents = _listdir(model_saves_path)

        for name in model_saves_file_names:
            exists = name in model_saves_contents
            fail_msg = "{} is not in {}; {}".format(name, model_saves_path, format_incorrect_info)
            self.assertTrue(exists, fail_msg)

            loc = _join(model_saves_path, name)
            isfile = _isfile(loc)
            fail_msg = "{} is not a file; {}".format(loc, format_incorrect_info)
            self.assertTrue(isfile, fail_msg)

        self._log_method_end(method_name)


def main():
    """Runs this module as an executable."""
    unittest.main(verbosity=1)


# - End of public attributes
# - Top level code


if __name__ == "__main__":
    main()

# - End of top level code

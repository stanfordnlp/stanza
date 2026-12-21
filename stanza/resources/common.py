"""
Common utilities for Stanza resources.
"""

from contextlib import contextmanager
import copy
from collections import defaultdict, namedtuple
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import requests
import shutil
import tempfile
import zipfile

import huggingface_hub
from packaging import version
from platformdirs import user_cache_dir
from tqdm.auto import tqdm

from stanza.utils.helper_func import make_table
from stanza.pipeline._constants import TOKENIZE, MWT, POS, LEMMA, DEPPARSE, NER, SENTIMENT
from stanza.pipeline.registry import PIPELINE_NAMES, PROCESSOR_VARIANTS
from stanza.resources.default_packages import PACKAGES
from stanza._version import __resources_version__

logger = logging.getLogger('stanza')

# set home dir for default
USER_CACHE_DIR = user_cache_dir('stanza', 'StanfordNLP', __resources_version__)
STANFORDNLP_RESOURCES_URL = 'https://nlp.stanford.edu/software/stanza/stanza-resources/'
STANZA_RESOURCES_GITHUB = 'https://raw.githubusercontent.com/stanfordnlp/stanza-resources/'
DEFAULT_RESOURCES_URL = os.getenv('STANZA_RESOURCES_URL', STANZA_RESOURCES_GITHUB + 'main')
DEFAULT_RESOURCES_VERSION = os.getenv(
    'STANZA_RESOURCES_VERSION',
    __resources_version__
)
DEFAULT_MODEL_URL = os.getenv('STANZA_MODEL_URL', 'default')
DEFAULT_MODEL_DIR = os.getenv(
    'STANZA_RESOURCES_DIR',
    os.path.join(USER_CACHE_DIR, 'resources')
)

PRETRAIN_NAMES = ("pretrain", "forward_charlm", "backward_charlm")

class ResourcesFileNotFoundError(FileNotFoundError):
    def __init__(self, resources_filepath):
        super().__init__(f"Resources file not found at: {resources_filepath}  Try to download the model again.")
        self.resources_filepath = resources_filepath

class UnknownLanguageError(ValueError):
    def __init__(self, unknown):
        super().__init__(f"Unknown language requested: {unknown}")
        self.unknown_language = unknown

class UnknownProcessorError(ValueError):
    def __init__(self, unknown):
        super().__init__(f"Unknown processor type requested: {unknown}")
        self.unknown_processor = unknown

class UnsafeResourceNameError(ValueError):
    """
    A language, processor or package name which is not safe to use as a directory or file name
    """
    NAME_RULE = "names of languages, processors and packages may only contain letters, digits, _ and -, and must not start with -"

    def __init__(self, description, name, source=None, rule=NAME_RULE):
        where = f" in {source}" if source else ""
        super().__init__(f"Refusing to use {description} {name!r}{where}: {rule}")
        self.name = name

# Language, processor and package names become directory and file names
# under the model directory, so they must be a single, plain path component.
# Allowing only these characters rules out .., /, \, drive letters such as C:,
# absolute paths and control characters, and every name ever published
# in resources.json fits
SAFE_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")

def check_resource_name(name, description, source=None):
    """
    Raise UnsafeResourceNameError unless name is safe to use as a single path component
    """
    if not isinstance(name, str) or SAFE_NAME_RE.fullmatch(name) is None:
        raise UnsafeResourceNameError(description, name, source)

# keys of a language's entry in resources.json
MODEL_VERSION = 'model_version'
ALTERNATE_MODEL_VERSION = 'alternate_model_version'
REVISIONS = 'revisions'

MODEL_VERSION_RE = re.compile(r"[0-9]+(\.[0-9]+)*")

def check_model_version(model_version, description, source=None):
    """
    Raise UnsafeResourceNameError unless model_version is numbers separated by dots, such as 1.16.0.2

    Model versions become part of the download url, as the tag of the language's models
    """
    if not isinstance(model_version, str) or MODEL_VERSION_RE.fullmatch(model_version) is None:
        raise UnsafeResourceNameError(description, model_version, source,
                                      rule="model versions must be numbers separated by dots, such as 1.16.0.2")

def _check_processor_packages(processors, description, source):
    """
    Check a dict of processor -> package name, as in a resources.json packages entry

    The package can also be a list of package names, and the processor
    "optional" holds a nested dict of the same form.
    """
    if not isinstance(processors, dict):
        raise UnsafeResourceNameError(description, processors, source)
    for processor, package in processors.items():
        check_resource_name(processor, f"processor in {description}", source)
        if processor == 'optional' and isinstance(package, dict):
            _check_processor_packages(package, f"optional processors in {description}", source)
            continue
        packages = package if isinstance(package, list) else [package]
        for name in packages:
            check_resource_name(name, f"{processor} package in {description}", source)

def validate_resources(resources, source=None):
    """
    Check that every name in resources which can become part of a path is safe

    resources.json comes from the network, and its language aliases,
    processor names, package names and dependency names are joined
    onto the model directory to decide where models are downloaded,
    where default.zip is extracted, and where models are loaded from.
    A name such as ../.. or an absolute path would move any of those
    outside the model directory.

    Raises UnsafeResourceNameError if anything is unsafe
    """
    if not isinstance(resources, dict):
        raise UnsafeResourceNameError("resources", type(resources).__name__, source)
    for lang, lang_resources in resources.items():
        if not isinstance(lang_resources, dict):
            # such as the url template
            continue
        check_resource_name(lang, "language", source)
        if 'alias' in lang_resources:
            check_resource_name(lang_resources['alias'], f"alias of {lang}", source)
            continue
        _validate_language(lang, lang_resources, source)

def _validate_model_map(description, models, source):
    """
    Check a dict of package -> model entry, the models of one processor

    An entry can be None, which in a revision means the model doesn't exist in that version
    """
    if not isinstance(models, dict):
        raise UnsafeResourceNameError(description, models, source)
    for package, entry in models.items():
        check_resource_name(package, f"{description} package", source)
        if not isinstance(entry, dict):
            continue
        dependencies = entry.get('dependencies', [])
        if not isinstance(dependencies, list):
            raise UnsafeResourceNameError(f"dependencies of {description} {package}", dependencies, source)
        for dependency in dependencies:
            if not isinstance(dependency, dict):
                raise UnsafeResourceNameError(f"dependency of {description} {package}", dependency, source)
            check_resource_name(dependency.get('model'), f"dependency processor of {description} {package}", source)
            check_resource_name(dependency.get('package'), f"dependency package of {description} {package}", source)

def _validate_revision(lang, model_version, revision, source):
    """
    Check the names in one revision: the changes which turn the next version's entry into this version's
    """
    description = f"{lang} revision {model_version}"
    check_model_version(model_version, f"revision of {lang}", source)
    if not isinstance(revision, dict) or not set(revision) <= {REVISION_MODELS, REVISION_FIELDS}:
        raise UnsafeResourceNameError(description, revision, source)
    models = revision.get(REVISION_MODELS, {})
    if not isinstance(models, dict):
        raise UnsafeResourceNameError(f"models of {description}", models, source)
    for processor, processor_models in models.items():
        check_resource_name(processor, f"processor of {description}", source)
        _validate_model_map(f"{description} {processor}", processor_models, source)
    fields = revision.get(REVISION_FIELDS, {})
    if not isinstance(fields, dict):
        raise UnsafeResourceNameError(f"fields of {description}", fields, source)
    # the fields replace those of the language's entry, so they are checked the same way
    _validate_language(description, {key: value for key, value in fields.items() if value is not None}, source, allow_revisions=False)

def _validate_language(lang, lang_resources, source, allow_revisions=True):
    """
    Check the names in one language's entry of resources.json
    """
    for key, value in lang_resources.items():
        if key in (MODEL_VERSION, ALTERNATE_MODEL_VERSION):
            check_model_version(value, f"{key} of {lang}", source)
            continue
        if not isinstance(value, dict):
            # such as default_md5 or lang_name
            continue
        check_resource_name(key, f"processor of {lang}", source)
        if key == REVISIONS and allow_revisions:
            for model_version, revision in value.items():
                _validate_revision(lang, model_version, revision, source)
        elif key == PACKAGES:
            for package_name, processors in value.items():
                check_resource_name(package_name, f"package name of {lang}", source)
                _check_processor_packages(processors, f"{lang} package {package_name}", source)
        elif key == 'default_processors':
            _check_processor_packages(value, f"{lang} default_processors", source)
        else:
            _validate_model_map(f"{lang} {key}", value, source)

# a revision has the models and the other fields which changed between that version and the next
REVISION_MODELS = 'models'
REVISION_FIELDS = 'fields'
# parts of a language's entry which describe its versions, not the models of one version
VERSION_KEYS = (MODEL_VERSION, ALTERNATE_MODEL_VERSION, 'alternate_default_md5', REVISIONS)
# fields which don't belong to any one model version, such as the language's name
UNVERSIONED_FIELDS = ('lang_name',)

def _is_model_map(key, value):
    return isinstance(value, dict) and key not in (PACKAGES, 'default_processors')

def version_entry(lang_resources):
    """
    A copy of a language's entry with only the models and fields of its current version

    The model_version, the fallbacks and the revisions are left out
    """
    entry = {}
    for key, value in lang_resources.items():
        if key in VERSION_KEYS:
            continue
        if _is_model_map(key, value):
            value = {package: ({k: v for k, v in model.items() if k != 'alternate_md5'} if isinstance(model, dict) else model)
                     for package, model in value.items()}
        entry[key] = copy.deepcopy(value)
    return entry

def revision_changes(entry, next_entry):
    """
    The revision which turns next_entry back into entry, both as returned by version_entry

    Only the models and fields which differ are included.  A model or
    field which entry doesn't have is None.
    """
    models = {}
    fields = {}
    for key in list(entry) + [key for key in next_entry if key not in entry]:
        if key in UNVERSIONED_FIELDS:
            continue
        value, next_value = entry.get(key), next_entry.get(key)
        if _is_model_map(key, value) or _is_model_map(key, next_value):
            value, next_value = value or {}, next_value or {}
            for package in list(value) + [package for package in next_value if package not in value]:
                if value.get(package) != next_value.get(package):
                    models.setdefault(key, {})[package] = copy.deepcopy(value.get(package))
        elif value != next_value:
            fields[key] = copy.deepcopy(value)
    revision = {}
    if models:
        revision[REVISION_MODELS] = models
    if fields:
        revision[REVISION_FIELDS] = fields
    return revision

def apply_revision(entry, revision):
    """
    Turn a version's entry into the previous version's entry by applying that version's revision
    """
    entry = copy.deepcopy(entry)
    for processor, models in revision.get(REVISION_MODELS, {}).items():
        processor_models = entry.setdefault(processor, {})
        for package, model in models.items():
            if model is None:
                processor_models.pop(package, None)
            else:
                processor_models[package] = copy.deepcopy(model)
        if not processor_models:
            del entry[processor]
    for key, value in revision.get(REVISION_FIELDS, {}).items():
        if value is None:
            entry.pop(key, None)
        else:
            entry[key] = copy.deepcopy(value)
    return entry

def _version_key(model_version):
    return [int(part) for part in model_version.split(".")]

class UnknownModelVersionError(ValueError):
    def __init__(self, lang, model_version, available):
        if available:
            message = f"Language {lang} has no model version {model_version}.  Available versions: {', '.join(available)}"
        else:
            message = f"Language {lang} has no model versions in this resources.json, so model_version={model_version} can't be used"
        super().__init__(message)
        self.model_version = model_version
        self.available = available

def available_model_versions(lang_resources):
    """
    The model versions of a language which can be downloaded: the current one and every earlier revision, oldest first
    """
    if MODEL_VERSION not in lang_resources:
        return []
    versions = list(lang_resources.get(REVISIONS, {})) + [lang_resources[MODEL_VERSION]]
    return sorted(set(versions), key=_version_key)

def model_version_entry(lang_resources, model_version):
    """
    The language's entry as it was at an earlier model version

    Each revision has the changes from the following version, so the
    revisions are applied from the newest back to model_version.
    Models which didn't change since model_version are taken from the
    current entry.
    """
    revisions = lang_resources.get(REVISIONS, {})
    entry = version_entry(lang_resources)
    for revision_version in sorted(revisions, key=_version_key, reverse=True):
        if _version_key(revision_version) < _version_key(model_version):
            break
        entry = apply_revision(entry, revisions[revision_version])
    entry[MODEL_VERSION] = model_version
    if 'lang_name' in lang_resources:
        entry['lang_name'] = lang_resources['lang_name']
    return entry

def select_model_version(resources, lang, model_version):
    """
    Return resources with lang's entry replaced by its entry at an earlier model version

    resources is not changed.  With model_version None, or the current
    model version, resources is returned as it is.  The earlier entry
    becomes the language's entry, so the downloads, dependencies and
    default packages all come from that version.

    Raises UnknownModelVersionError if the language has no such version
    """
    if model_version is None:
        return resources
    lang_resources = resources[lang]
    if model_version == lang_resources.get(MODEL_VERSION):
        return resources
    if MODEL_VERSION not in lang_resources or model_version not in lang_resources.get(REVISIONS, {}):
        raise UnknownModelVersionError(lang, model_version, available_model_versions(lang_resources))
    resources = dict(resources)
    resources[lang] = model_version_entry(lang_resources, model_version)
    return resources

ModelSpecification = namedtuple('ModelSpecification', ['processor', 'package', 'dependencies'])

def ensure_dir(path):
    """
    Create dir in case it does not exist.
    """
    Path(path).mkdir(parents=True, exist_ok=True)

def get_md5(path):
    """
    Get the MD5 value of a path.
    """
    try:
        with open(path, 'rb') as fin:
            data = fin.read()
    except OSError as e:
        if not e.filename:
            e.filename = path
        raise
    return hashlib.md5(data).hexdigest()

def _is_within_directory(directory, target):
    """
    Check that `target` resolves to a path inside `directory`.
    """
    directory = os.path.realpath(directory)
    target = os.path.realpath(target)
    return os.path.commonpath([directory]) == os.path.commonpath([directory, target])

def unzip(path, filename):
    """
    Fully unzip a file `filename` that's in a directory `dir`.

    Before unzipping, paths are checked so that a 'zip slip' error cannot happen.
    See https://github.com/stanfordnlp/stanza/security/advisories/GHSA-2fwf-f686-7p34
    """
    logger.debug(f'Unzip: {path}/{filename}...')
    with zipfile.ZipFile(os.path.join(path, filename)) as f:
        for member in f.namelist():
            member_path = os.path.join(path, member)
            if not _is_within_directory(path, member_path):
                raise ValueError(
                    f"Zip file {filename} contains an entry that would extract "
                    f"outside of the target directory: {member}"
                )
        f.extractall(path)

def get_root_from_zipfile(filename):
    """
    Get the root directory from a archived zip file.
    """
    zf = zipfile.ZipFile(filename, "r")
    assert len(zf.filelist) > 0, \
        f"Zip file at f{filename} seems to be corrupted. Please check it."
    return os.path.dirname(zf.filelist[0].filename)

def file_exists(path, md5):
    """
    Check if the file at `path` exists and match the provided md5 value.
    """
    return os.path.exists(path) and get_md5(path) == md5

def assert_file_exists(path, md5=None, alternate_md5=None):
    if not os.path.exists(path):
        raise FileNotFoundError(errno.ENOENT, "Cannot find expected file", path)
    if md5:
        file_md5 = get_md5(path)
        if file_md5 != md5:
            if file_md5 == alternate_md5:
                logger.debug("Found a possibly older version of file %s, md5 %s instead of %s", path, alternate_md5, md5)
            else:
                raise ValueError("md5 for %s is %s, expected %s" % (path, file_md5, md5))

_HF_URL_RE = re.compile(
    r'^https://huggingface\.co/(?P<repo_id>[^/]+/[^/]+)/resolve/(?P<revision>[^/]+)/(?P<filename>.+)$'
)

def _parse_hf_url(url):
    m = _HF_URL_RE.match(url)
    if m is None:
        return None
    return m.group('repo_id'), m.group('revision'), m.group('filename')

def download_file(url, path, proxies, raise_for_status=False):
    """
    Download a URL into a file as specified by `path`.

    For HuggingFace Hub URLs (when no proxy is configured), routes through
    huggingface_hub so that Xet, retries, and auth are handled correctly.
    Falls back to raw requests for non-HF URLs or when proxies are in use.
    """
    hf_parts = _parse_hf_url(url)
    if hf_parts is not None and not proxies:
        repo_id, revision, filename = hf_parts
        # TODO: here we could use local_dir, but the local layout
        #   en/constituency/ptb3-revised_electra-large.pt
        # unfortunately does not match the HF layout
        #   https://huggingface.co/stanfordnlp/stanza-en/resolve/v1.13.0/models/constituency/ptb3-revised_electra-large.pt
        kwargs = dict(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        # local_dir_use_symlinks was removed in v1.0; only pass it on older versions
        # the problem here is that older versions might unexpectedly produce
        # symlinks here
        if version.parse(huggingface_hub.__version__) < version.parse("1.0.0"):
            kwargs["local_dir_use_symlinks"] = False
        cached = huggingface_hub.hf_hub_download(**kwargs)
        # copyfile copies only the contents, so the new file gets the
        # same umask-based permissions as a file written by requests.
        # The permissions of the cached file are not suitable to copy:
        # huggingface_hub marks blobs in its shared store read-only,
        # and possibly unreadable by group and other.
        shutil.copyfile(cached, path)
        return 200

    verbose = logger.level in [0, 10, 20]
    r = requests.get(url, stream=True, proxies=proxies)
    if raise_for_status:
        r.raise_for_status()
    with open(path, 'wb') as f:
        file_size = r.headers.get('content-length', None)
        if file_size:
            file_size = int(file_size)
        default_chunk_size = 131072
        desc = 'Downloading ' + url
        with tqdm(total=file_size, unit='B', unit_scale=True, \
            disable=not verbose, desc=desc) as pbar:
            for chunk in r.iter_content(chunk_size=default_chunk_size):
                if chunk:
                    f.write(chunk)
                    f.flush()
                    pbar.update(len(chunk))
    return r.status_code

def request_file(url, path, proxies=None, md5=None, raise_for_status=False, log_info=True, alternate_md5=None):
    """
    A complete wrapper over download_file() that also make sure the directory of
    `path` exists, and that a file matching the md5 value does not exist.

    alternate_md5 allows for an alternate md5 that is acceptable (such as if an older version of a file is okay)
    """
    basedir = Path(path).parent
    ensure_dir(basedir)
    if file_exists(path, md5):
        if log_info:
            logger.info(f'File exists: {path}')
        else:
            logger.debug(f'File exists: {path}')
        return
    # We write data first to a temporary directory,
    # then use os.replace() so that multiple processes
    # running at the same time don't clobber each other
    # with partially downloaded files
    # This was especially common with resources.json
    with tempfile.TemporaryDirectory(dir=basedir) as temp:
        temppath = os.path.join(temp, os.path.split(path)[-1])
        download_file(url, temppath, proxies, raise_for_status)
        os.replace(temppath, path)
    assert_file_exists(path, md5, alternate_md5)
    if log_info:
        logger.info(f'Downloaded file to {path}')
    else:
        logger.debug(f'Downloaded file to {path}')

def sort_processors(processor_list):
    sorted_list = []
    for processor in PIPELINE_NAMES:
        for item in processor_list:
            if item[0] == processor:
                sorted_list.append(item)
    # going just by processors in PIPELINE_NAMES, this drops any names
    # which are not an official processor but might still be useful
    # check the list and append them to the end
    # this is especially useful when downloading pretrain or charlm models
    for processor in processor_list:
        for item in sorted_list:
            if processor[0] == item[0]:
                break
        else:
            sorted_list.append(item)
    return sorted_list

def add_mwt(processors, resources, lang):
    """Add mwt if tokenize is passed without mwt.

    If tokenize is in the list, but mwt is not, and there is a corresponding
    tokenize and mwt pair in the resources file, mwt is added so no missing
    mwt errors are raised.
    """
    if MWT in processors:
        return

    value = processors[TOKENIZE]
    if value in resources[lang][PACKAGES] and MWT in resources[lang][PACKAGES][value]:
        logger.warning("Language %s package %s expects mwt, which has been added", lang, value)
        processors[MWT] = value
    elif (value in resources[lang][TOKENIZE] and MWT in resources[lang] and value in resources[lang][MWT]):
        logger.warning("Language %s package %s expects mwt, which has been added", lang, value)
        processors[MWT] = value
    elif value in resources[lang][TOKENIZE] and MWT in resources[lang]:
        if value.endswith("_nocharlm") or value.endswith("_charlm"):
            value = value.rsplit("_", maxsplit=1)[0]
            if value in resources[lang][MWT]:
                logger.warning("Language %s package %s expects mwt, which has been added", lang, value)
                processors[MWT] = value

def maintain_processor_list(resources, lang, package, processors, allow_pretrain=False, maybe_add_mwt=True):
    """
    Given a parsed resources file, language, and possible package
    and/or processors, expands the package to the list of processors

    Returns a list of processors
    Each item in the list of processors is a pair:
      name, then a list of ModelSpecification
    so, for example:
      [['pos', [ModelSpecification(processor='pos', package='gsd', dependencies=None)]],
       ['depparse', [ModelSpecification(processor='depparse', package='gsd', dependencies=None)]]]
    """
    processor_list = defaultdict(list)
    # resolve processor models
    if processors:
        logger.debug(f'Processing parameter "processors"...')
        if maybe_add_mwt and TOKENIZE in processors and MWT not in processors:
            add_mwt(processors, resources, lang)
        for key, plist in processors.items():
            if not isinstance(key, str):
                raise ValueError("Processor names must be strings")
            if not isinstance(plist, (tuple, list, str)):
                raise ValueError("Processor values must be strings")
            if isinstance(plist, str):
                plist = [plist]
            if key not in PIPELINE_NAMES:
                if not allow_pretrain or key not in PRETRAIN_NAMES:
                    raise UnknownProcessorError(key)
            for value in plist:
                # check if keys and values can be found
                if key in resources[lang] and value in resources[lang][key]:
                    logger.debug(f'Found {key}: {value}.')
                    processor_list[key].append(value)
                # allow values to be default in some cases
                elif PACKAGES in resources[lang] and value in resources[lang][PACKAGES] and key in resources[lang][PACKAGES][value]:
                    logger.debug(
                        f'Found {key}: {resources[lang][PACKAGES][value][key]}.'
                    )
                    processor_list[key].append(resources[lang][PACKAGES][value][key])
                # optional defaults will be activated if specifically turned on
                elif PACKAGES in resources[lang] and value in resources[lang][PACKAGES] and 'optional' in resources[lang][PACKAGES][value] and key in resources[lang][PACKAGES][value]['optional']:
                    logger.debug(
                        f"Found {key}: {resources[lang][PACKAGES][value]['optional'][key]}."
                    )
                    processor_list[key].append(resources[lang][PACKAGES][value]['optional'][key])
                # allow processors to be set to variants that we didn't implement
                elif value in PROCESSOR_VARIANTS[key]:
                    logger.debug(
                        f'Found {key}: {value}. '
                        f'Using external {value} variant for the {key} processor.'
                    )
                    processor_list[key].append(value)
                # allow lemma to be set to "identity"
                elif key == LEMMA and value == 'identity':
                    logger.debug(
                        f'Found {key}: {value}. Using identity lemmatizer.'
                    )
                    processor_list[key].append(value)
                # not a processor in the officially supported processor list
                elif key not in resources[lang]:
                    logger.debug(
                        f'{key}: {value} is not officially supported by Stanza, '
                        f'loading it anyway.'
                    )
                    processor_list[key].append(value)
                # cannot find the package for a processor and warn user
                else:
                    logger.warning(
                        f'Can not find {key}: {value} from official model list. '
                        f'Ignoring it.'
                    )
    # resolve package
    if package:
        logger.debug(f'Processing parameter "package"...')
        if PACKAGES in resources[lang] and package in resources[lang][PACKAGES]:
            for key, value in resources[lang][PACKAGES][package].items():
                if key != 'optional' and key not in processor_list:
                    logger.debug(f'Found {key}: {value}.')
                    processor_list[key].append(value)
        else:
            flag = False
            for key in PIPELINE_NAMES:
                if key not in resources[lang]: continue
                if package in resources[lang][key]:
                    flag = True
                    if key not in processor_list:
                        logger.debug(f'Found {key}: {package}.')
                        processor_list[key].append(package)
                    else:
                        logger.debug(
                            f'{key}: {package} is overwritten by '
                            f'{key}: {processors[key]}.'
                        )
            if not flag: logger.warning((f'Can not find package: {package}.'))
    processor_list = [[key, [ModelSpecification(processor=key, package=value, dependencies=None) for value in plist]] for key, plist in processor_list.items()]
    processor_list = sort_processors(processor_list)
    return processor_list

def add_dependencies(resources, lang, processor_list):
    """
    Expand the processor_list as given in maintain_processor_list to have the dependencies

    Still a list of model types to ModelSpecifications
    the dependencies are tuples: name and package
    for example:
    [['pos', (ModelSpecification(processor='pos', package='gsd', dependencies=(('pretrain', 'gsd'),)),)],
     ['depparse', (ModelSpecification(processor='depparse', package='gsd', dependencies=(('pretrain', 'gsd'),)),)]]
    """
    lang_resources = resources[lang]
    for item in processor_list:
        processor, model_specs = item
        new_model_specs = []
        for model_spec in model_specs:
            # skip dependency checking for external variants of processors and identity lemmatizer
            if not any([
                    model_spec.package in PROCESSOR_VARIANTS[processor],
                    processor == LEMMA and model_spec.package == 'identity'
                ]):
                dependencies = lang_resources.get(processor, {}).get(model_spec.package, {}).get('dependencies', [])
                dependencies = [(dependency['model'], dependency['package']) for dependency in dependencies]
                model_spec = model_spec._replace(dependencies=tuple(dependencies))
                logger.debug("Found dependencies %s for processor %s model %s", dependencies, processor, model_spec.package)
            new_model_specs.append(model_spec)
        item[1] = tuple(new_model_specs)
    return processor_list

def flatten_processor_list(processor_list):
    """
    The flattened processor list is just a list of types & packages

    For example:
      [['pos', 'gsd'], ['depparse', 'gsd'], ['pretrain', 'gsd']]
    """
    flattened_processor_list = []
    dependencies_list = []
    for item in processor_list:
        processor, model_specs = item
        for model_spec in model_specs:
            package = model_spec.package
            dependencies = model_spec.dependencies
            flattened_processor_list.append([processor, package])
            if dependencies:
                dependencies_list += [tuple(dependency) for dependency in dependencies]
    dependencies_list = [list(item) for item in set(dependencies_list)]
    for processor, package in dependencies_list:
        logger.debug(f'Find dependency {processor}: {package}.')
    flattened_processor_list += dependencies_list
    return flattened_processor_list

def set_logging_level(logging_level, verbose):
    # Check verbose for easy logging control
    if verbose == False:
        logging_level = 'ERROR'
    elif verbose == True:
        logging_level = 'INFO'

    if logging_level is None:
        # default logging level of INFO is set in stanza.__init__
        # but the user may have set it via the logging API
        # it should NOT be 0, but let's check to be sure...
        if logger.level == 0:
            logger.setLevel('INFO')
        return logger.level

    # Set logging level
    logging_level = logging_level.upper()
    all_levels = ['DEBUG', 'INFO', 'WARNING', 'WARN', 'ERROR', 'CRITICAL', 'FATAL']
    if logging_level not in all_levels:
        raise ValueError(
            f"Unrecognized logging level for pipeline: "
            f"{logging_level}. Must be one of {', '.join(all_levels)}."
        )
    logger.setLevel(logging_level)
    return logger.level

@contextmanager
def logging_level_context(logging_level, verbose):
    """
    Context manager that temporarily sets the stanza logger level for the
    duration of a managed block, then restores the original level on exit
    (including when the block raises an exception).

    If both arguments are None the logger is left completely untouched and
    no save/restore overhead is incurred.

    Example:
        with logging_level_context(logging_level, verbose):
            do_work()
        # logger level is back to whatever it was before do_work()
    """
    if logging_level is None and verbose is None:
        yield
        return

    original_level = logger.level
    try:
        set_logging_level(logging_level, verbose)
        yield
    finally:
        logger.setLevel(original_level)

def process_pipeline_parameters(lang, model_dir, package, processors):
    # Check parameter types and convert values to lower case
    if isinstance(lang, str):
        lang = lang.strip().lower()
    elif lang is not None:
        raise TypeError(
            f"The parameter 'lang' should be str, "
            f"but got {type(lang).__name__} instead."
        )

    if isinstance(model_dir, str):
        model_dir = model_dir.strip()
    elif model_dir is not None:
        raise TypeError(
            f"The parameter 'model_dir' should be str, "
            f"but got {type(model_dir).__name__} instead."
        )

    if isinstance(processors, (str, list, tuple)):
        # Special case: processors is str, compatible with older version
        # also allow for setting alternate packages for these processors
        # via the package argument
        if package is None:
            # each processor will be 'default' for this language
            package = defaultdict(lambda: 'default')
        elif isinstance(package, str):
            # same, but now the named package will be the default instead
            default = package
            package = defaultdict(lambda: default)
        elif isinstance(package, dict):
            # the dictionary of packages will be used to build the processors dict
            # any processor not specified in package will be 'default'
            package = defaultdict(lambda: 'default', package)
        else:
            raise TypeError(
                f"The parameter 'package' should be None, str, or dict, "
                f"but got {type(package).__name__} instead."
            )
        if isinstance(processors, str):
            processors = [x.strip().lower() for x in processors.split(",")]
        processors = {
            processor: package[processor] for processor in processors
        }
        package = None
    elif isinstance(processors, dict):
        processors = {
            k.strip().lower(): ([v_i.strip().lower() for v_i in v] if isinstance(v, (tuple, list)) else v.strip().lower())
            for k, v in processors.items()
        }
    elif processors is not None:
        raise TypeError(
            f"The parameter 'processors' should be dict or str, "
            f"but got {type(processors).__name__} instead."
        )

    if isinstance(package, str):
        package = package.strip().lower()
    elif package is not None:
        raise TypeError(
            f"The parameter 'package' should be str, or a dict if 'processors' is a str, "
            f"but got {type(package).__name__} instead."
        )

    return lang, model_dir, package, processors

def download_resources_json(model_dir=DEFAULT_MODEL_DIR,
                            resources_url=DEFAULT_RESOURCES_URL,
                            resources_branch=None,
                            resources_version=DEFAULT_RESOURCES_VERSION,
                            resources_filepath=None,
                            proxies=None):
    """
    Downloads resources.json to obtain latest packages.
    """
    if resources_url == DEFAULT_RESOURCES_URL and resources_branch is not None:
        resources_url = STANZA_RESOURCES_GITHUB + resources_branch
    # handle short name for resources urls; otherwise treat it as url
    if resources_url.lower() in ('stanford', 'stanfordnlp'):
        resources_url = STANFORDNLP_RESOURCES_URL
    resources_url = f'{resources_url}/resources_{resources_version}.json'
    logger.debug('Downloading resource file from %s', resources_url)
    if resources_filepath is None:
        resources_filepath = os.path.join(model_dir, 'resources.json')
    # make request
    request_file(
        resources_url,
        resources_filepath,
        proxies,
        raise_for_status=True
    )


def load_resources_json(model_dir=DEFAULT_MODEL_DIR, resources_filepath=None):
    """
    Unpack the resources json file from the given model_dir

    Every name in it which can become part of a path is checked with
    validate_resources, so nothing loaded from it can point outside the model directory.
    """
    if resources_filepath is None:
        resources_filepath = os.path.join(model_dir, 'resources.json')
    if not os.path.exists(resources_filepath):
        raise ResourcesFileNotFoundError(resources_filepath)
    with open(resources_filepath, encoding="utf-8") as fin:
        resources = json.load(fin)
    validate_resources(resources, resources_filepath)
    return resources

def get_language_resources(resources, lang):
    """
    Get the resources for a lang from an already loaded resources json, following 'alias' if needed
    """
    if lang not in resources:
        return None

    lang_resources = resources[lang]
    while 'alias' in lang_resources:
        lang = lang_resources['alias']
        lang_resources = resources[lang]

    return lang_resources

def list_available_languages(model_dir=DEFAULT_MODEL_DIR,
                             resources_url=DEFAULT_RESOURCES_URL,
                             resources_branch=None,
                             resources_version=DEFAULT_RESOURCES_VERSION,
                             proxies=None):
    """
    List the non-alias languages in the resources file
    """
    download_resources_json(model_dir, resources_url, resources_branch, resources_version, resources_filepath=None, proxies=proxies)
    resources = load_resources_json(model_dir)
    # isinstance(str) is because of fields such as "url"
    # 'alias' is because we want to skip German, alias of de, for example
    languages = [lang for lang in resources
                 if not isinstance(resources[lang], str) and 'alias' not in resources[lang]]
    languages = sorted(languages)
    return languages

def expand_model_url(resources, model_url):
    """
    Returns the url in the resources dict if model_url is default, or returns the model_url
    """
    return resources['url'] if model_url.lower() == 'default' else model_url

def request_versioned_file(url, resources, lang, resources_version, filename, path, proxies=None, md5=None, alternate_md5=None, log_info=True):
    """
    Download one file of a language from that language's model_version

    Each language in resources.json has a model_version, which is the
    tag of its files on HuggingFace: v1.16.0 at the release, then
    v1.16.0.1, v1.16.0.2, ... as the language's models are updated.
    A resources.json without model_version uses resources_version for
    every language.

    If the download fails and the language has an alternate_model_version,
    the file is downloaded from that version instead, accepting either
    md5.  That covers a resources.json which was published before the
    new version was tagged on HuggingFace.
    """
    lang_resources = resources.get(lang, {})
    model_version = lang_resources.get('model_version', resources_version)
    try:
        request_file(
            url.format(resources_version=model_version, lang=lang, filename=filename),
            path,
            proxies,
            md5=md5,
            log_info=log_info,
            alternate_md5=alternate_md5,
        )
    except Exception as e:
        fallback_version = lang_resources.get('alternate_model_version', None)
        if fallback_version is None or fallback_version == model_version:
            raise
        logger.warning("Could not download %s for %s from version %s: %s  Trying the previous version, %s",
                       filename, lang, model_version, e, fallback_version)
        request_file(
            url.format(resources_version=fallback_version, lang=lang, filename=filename),
            path,
            proxies,
            md5=md5,
            log_info=log_info,
            alternate_md5=alternate_md5,
        )

class ModelVersionMismatchError(ValueError):
    """
    The models on disk are not the requested model version, and downloading them was turned off
    """
    def __init__(self, lang, model_version, model_dir, problems):
        lines = "\n".join(f"  {path}: {problem}" for path, problem in problems)
        super().__init__(f"download_method=None, so no models were downloaded, but these models in {model_dir} "
                         f"are not model_version {model_version} of {lang}:\n{lines}\n"
                         f"Download that version first, with a Pipeline or stanza.download() using model_version={model_version!r} "
                         f"and a download_method other than None")
        self.problems = problems

def check_model_files(download_list, resources, lang, model_dir, model_version):
    """
    Check that each model in download_list is on disk with exactly its md5 in resources, without downloading anything

    The md5 must be the model's own, not its alternate_md5, since a
    file which only matches that is from a different model version.

    Raises ModelVersionMismatchError listing every model which is missing or different
    """
    check_resource_name(lang, "language")
    problems = []
    for key, value in download_list:
        check_resource_name(key, "processor")
        check_resource_name(value, f"{key} package")
        path = os.path.join(model_dir, lang, key, f'{value}.pt')
        relative_path = os.path.join(lang, key, f'{value}.pt')
        expected = resources.get(lang, {}).get(key, {}).get(value, {}).get('md5')
        if expected is None:
            problems.append((relative_path, f"not a model of version {model_version}"))
        elif not os.path.exists(path):
            problems.append((relative_path, "missing"))
        else:
            actual = get_md5(path)
            if actual != expected:
                problems.append((relative_path, f"md5 {actual}, but version {model_version} has {expected}"))
    if problems:
        raise ModelVersionMismatchError(lang, model_version, model_dir, problems)

def download_models(download_list,
                    resources,
                    lang,
                    model_dir=DEFAULT_MODEL_DIR,
                    resources_version=DEFAULT_RESOURCES_VERSION,
                    model_url=DEFAULT_MODEL_URL,
                    proxies=None,
                    log_info=True):
    # the names become the download path under model_dir
    # resources from load_resources_json are already checked, but the
    # download list and resources can also come straight from the caller
    check_resource_name(lang, "language")
    for key, value in download_list:
        check_resource_name(key, "processor")
        check_resource_name(value, f"{key} package")

    lang_name = resources.get(lang, {}).get('lang_name', lang)
    download_table = make_table(['Processor', 'Package'], download_list)
    if log_info:
        log_msg = logger.info
    else:
        log_msg = logger.debug
    log_msg(
        f'Downloading these customized packages for language: '
        f'{lang} ({lang_name})...\n{download_table}'
    )

    url = expand_model_url(resources, model_url)

    # Download packages
    for key, value in download_list:
        try:
            model_entry = resources[lang][key][value]
            md5 = model_entry['md5']
        except KeyError as e:
            raise ValueError(
                f'Cannot find the following processor and model name combination: '
                f'{key}, {value}. Please check if you have provided the correct model name.'
            ) from e
        request_versioned_file(
            url,
            resources,
            lang,
            resources_version,
            f"{key}/{value}.pt",
            os.path.join(model_dir, lang, key, f'{value}.pt'),
            proxies,
            md5=md5,
            alternate_md5=model_entry.get('alternate_md5', None),
            log_info=log_info,
        )

# main download function
def download(
        lang='en',
        model_dir=DEFAULT_MODEL_DIR,
        package='default',
        processors={},
        logging_level=None,
        verbose=None,
        resources_url=DEFAULT_RESOURCES_URL,
        resources_branch=None,
        resources_version=DEFAULT_RESOURCES_VERSION,
        model_url=DEFAULT_MODEL_URL,
        proxies=None,
        download_json=True,
        model_version=None
    ):
    """
    Download the models for a language

    model_version picks an earlier version of the language's models,
    such as "1.16.0" after updates to "1.16.0.2", from the versions
    listed in resources.json.  By default, the current version is used.
    """

    # Temporarily adjust the log level for the duration of the download,
    # then restore it automatically.  If the caller passed neither argument
    # the logger is left completely untouched.
    # See https://github.com/stanfordnlp/stanza/issues/1418
    with logging_level_context(logging_level, verbose):
        # process different pipeline parameters
        lang, model_dir, package, processors = process_pipeline_parameters(
            lang, model_dir, package, processors
        )
 
        if download_json or not os.path.exists(os.path.join(model_dir, 'resources.json')):
            if not download_json:
                logger.warning("Asked to skip downloading resources.json, but the file does not exist.  Downloading anyway")
            download_resources_json(model_dir, resources_url, resources_branch, resources_version, resources_filepath=None, proxies=proxies)

        resources = load_resources_json(model_dir)
        if lang not in resources:
            raise UnknownLanguageError(lang)
        if 'alias' in resources[lang]:
            logger.info(f'"{lang}" is an alias for "{resources[lang]["alias"]}"')
            lang = resources[lang]['alias']
        # lang is the directory default.zip is downloaded to and extracted in
        check_resource_name(lang, "language")
        resources = select_model_version(resources, lang, model_version)
        lang_name = resources.get(lang, {}).get('lang_name', lang)
        url = expand_model_url(resources, model_url)

        # Default: download zipfile and unzip
        if package == 'default' and (processors is None or len(processors) == 0):
            logger.info(
                f'Downloading default packages for language: {lang} ({lang_name}) ...'
            )
            # want the URL to become, for example:
            # https://huggingface.co/stanfordnlp/stanza-af/resolve/v1.3.0/models/default.zip
            # so we hopefully start from
            # https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/v{resources_version}/models/{filename}
            # where the version filled in is the language's model_version
            #
            # alternate_default_md5 is the md5 of the default.zip in the
            # alternate_model_version, used if the model_version can't be downloaded
            request_versioned_file(
                url,
                resources,
                lang,
                resources_version,
                "default.zip",
                os.path.join(model_dir, lang, f'default.zip'),
                proxies,
                md5=resources[lang]['default_md5'],
                alternate_md5=resources[lang].get('alternate_default_md5', None),
            )
            unzip(os.path.join(model_dir, lang), 'default.zip')
            download_list = [['zip', 'default.zip']]
        # Customize: maintain download list
        else:
            download_list = maintain_processor_list(resources, lang, package, processors, allow_pretrain=True)
            download_list = add_dependencies(resources, lang, download_list)
            download_list = flatten_processor_list(download_list)
            download_models(download_list=download_list,
                            resources=resources,
                            lang=lang,
                            model_dir=model_dir,
                            resources_version=resources_version,
                            model_url=model_url,
                            proxies=proxies,
                            log_info=True)
        logger.info(f'Finished downloading models and saved to {model_dir}')
        return download_list

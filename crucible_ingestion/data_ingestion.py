# packages
import logging
import requests
from .constants import sql_import_attr, sql_export_attr
import orjson
from crucible.models import Dataset, Sample
from crucible.utils.identifiers import is_mfid
from .utils import sanitize_metadata, get_ingestion_githash
from .ingestors.registry import find_supported_ingestor
from .ingestors.crucible_ingestor import cleanup_tmp_files
from .packet import IngestionPacket
from .client import get_client
logger = logging.getLogger(__name__)

def find_existing_sample(sample):
    """Return the Crucible record for this sample if it already exists, else None.

    unique_id is authoritative when the ingestor supplied one. Falling back to the
    name is only safe for samples with no id, since names are not unique within a
    project.
    """
    unique_id = sample.get('unique_id')
    if unique_id:
        try:
            return get_client().samples.get(unique_id)
        except requests.exceptions.HTTPError as err:
            if err.response is not None and err.response.status_code == 404:
                return None
            raise

    found = get_client().samples.list(sample_name=sample['sample_name'],
                                      project_id=sample.get('project_id'))
    if len(found) > 1:
        raise ValueError(
            f"unique_id not provided and sample name {sample['sample_name']!r} is ambiguous "
            f"in project {sample.get('project_id')!r}: {[s['unique_id'] for s in found]}"
        )
    return found[0] if found else None


def flatten_dataset_record(record):
    """Fill the flat owner, project and instrument fields from the nested objects
    API 4.0 returns, keeping any flat value the server still sends."""
    if record is None:
        return None
    record = dict(record)
    owner = record.get('owner') or {}
    project = record.get('project') or {}
    instrument = record.get('instrument') or {}
    nested = {
        'owner_orcid': owner.get('orcid') or owner.get('unique_id'),
        'project_id': project.get('project_id'),
        'instrument_mfid': instrument.get('unique_id'),
        'instrument_id': instrument.get('instrument_id'),
        'instrument_name': instrument.get('instrument_name'),
    }
    for key, value in nested.items():
        if record.get(key) in (None, '') and value not in (None, ''):
            record[key] = value
    return record


def populate_existing_ds_info(ig, populate_fields):
    if not is_mfid(ig.unique_id):
        logger.info(f'{ig.unique_id!r} is not an MFID, so no dataset record can exist for it')
        return ig, None
    try:
        found_ds = flatten_dataset_record(
            get_client().datasets.get(ig.unique_id, include_metadata=True))
        assoc_files = get_client().datasets.list_files(ig.unique_id)
        logger.info(f'{found_ds=}')

    except requests.exceptions.HTTPError as err:
        if err.response is None or err.response.status_code != 404:
            raise
        logger.info(f'no existing dataset record for {ig.unique_id}')
        found_ds, assoc_files = None, []

    if found_ds is None:
        return ig, None
    
    # populate required info in IG
    for k in populate_fields:
        if found_ds.get(k) not in (None, "", "unknown"):
            setattr(ig, k, found_ds[k])

    # populate associated files
    for af in assoc_files:
        ig.associated_files[af['filename']] = {'size': af['size'], 
                                               'sha256_hash': af['sha256_hash']}
    return ig, found_ds
        

def parse(dataset_to_process, dsid, ingestion_class=None, cleanup=True, file_name=None):
    """Parse a file into an IngestionPacket, or None if no ingestor supports it.

    Args:
        cleanup: Remove TMP_DIR before returning. Pass False when the caller still
            needs the child files the ingestor extracted there.
        file_name: The original file name (with extension), when the real read
            path (dataset_to_process) is an opaque storage key that carries no
            name of its own. Optional; omit for legacy callers.
    """
    logger.info("running build packet...")
    ig, ingestion_class = find_supported_ingestor(dataset_to_process, dsid, ingestion_class,
                                                   file_name=file_name)
    if ig is None:
        logger.warning("Tried all ingestors with no matches found")
        return None

    # check if the dataset already exists; reinstantiate ig with info
    populate_fields = ['dataset_name', 'public', 'owner_orcid',
                       'project_id', 'measurement', 'session_name',
                       'instrument_name', 'instrument_id', 'instrument_mfid',
                       'data_type', 'timestamp', 'data_format']

    ig, found_ds = populate_existing_ds_info(ig, populate_fields)

    # parse the file + add any additional metadata
    try:
        ig.setup_data()
    except Exception:
        ig.cleanup()
        raise

    # if found; overwrite parsed data with what already existed in SQL
    # to overwrite use "update" endpoint; not "ingestion-request"
    if found_ds:
        ig.to_ig_from_sql(found_ds, sql_import_attr)
        logger.info("updated Ingestor object with found data")

        # After merging Crucible scientific_metadata, honour any uploader-specified exclusions.
        # "skipped thin films" is only present for Nirvana "from file" mode with user exclusions.
        skipped = set(ig.scientific_metadata.get("skipped thin films", []))
        for sample in ig.samples:
            if sample.get("unique_id") in skipped:
                sample["link_to_dataset"] = False
        if skipped:
            ig.children = [c for c in ig.children
                           if not set(c.get("sample_links", [])).intersection(skipped)]

    else:
        logger.info("no dataset found to update from")

    ingestion_class = ig.ingestion_class
    md = orjson.loads(orjson.dumps(sanitize_metadata(ig.scientific_metadata),
                                   option=orjson.OPT_SERIALIZE_NUMPY))

    skip_fields = {'keywords', 'ingestion_class', 'thumbnails',
                   'scientific_metadata', 'acl', 'ingestion_githash'}

    D = {k: getattr(ig, k) for k in sql_export_attr if k not in skip_fields}

    packet = IngestionPacket(
            unique_id=ig.unique_id,
            file_to_upload = ig.file_to_upload,
            ingestion_class=ig.ingestion_class,
            dataset_fields=D,
            scientific_metadata=md,
            keywords=[kw for kw in ig.keywords if isinstance(kw, str) and kw != ""],
            samples=ig.samples,
            children=ig.children,
            thumbnails=ig.thumbnails,
        )

    if cleanup:
        ig.cleanup()

    return packet


def push_file(dsid, path, ingestion_class = None):
    """Upload a file without requesting ingestion, and record on its ingestion request
    the class and code version that parsed it locally.

    Use this when the packet was parsed client-side: the bytes still need to reach
    storage, and the ingestion_request row is where a file's provenance lives, but there
    is nothing left for the server to extract.
    """
    # uploads the file to GCS and adds a 'not_requested' record to the ingestion_request table
    add_file_response = get_client().datasets.add_file(dataset_mfid = dsid,
                                                       file_path = path,
                                                       ingestion_class = ingestion_class,
                                                       skip_ingestion = True)

    ingestion_request = add_file_response['ingestion_request']
    if ingestion_request is None:
        # the file was already in the dataset, so add_file deduped and created no request
        logger.info(f"{path} already present in {dsid}; "
                    "no ingestion request to record provenance on")
        return add_file_response

    get_client().ingestions.update(ingestion_request['id'],
                                   status = 'not_requested',
                                   ingestion_githash = get_ingestion_githash())
    return add_file_response


PATCHABLE_DATASET_FIELDS = ('dataset_name', 'measurement', 'data_format', 'data_type',
                            'session_name', 'timestamp')


def _owner_ref_from_orcid(fields):
    fields = dict(fields)
    orcid = fields.pop('owner_orcid', None)
    owner = fields.pop('owner', None)
    if not fields.get('owner_ref'):
        ref = owner or orcid
        if ref:
            fields['owner_ref'] = ref
    return fields


def push_packet(packet, include_file=False, skip_child_ingestion=False):
    # send the data
    # unique_id goes in the path, not the body, and the patch route rejects owner_orcid
    # and project_id. To set the project from the parsed packet, call:
    # get_client().datasets.reassign_project(packet.unique_id, "MFP12345", confirm=True)
    # -- likely only when the project_id is None.
    #
    # An empty value is dropped rather than sent: the patch route assigns whatever it is
    # given, so a field the parse did not fill would blank the stored one.
    update_fields = {k: v for k, v in packet.dataset_fields.items()
                     if k in PATCHABLE_DATASET_FIELDS and v not in (None, '')}
    ds = get_client().datasets.update(packet.unique_id, **update_fields)

    instrument_mfid = packet.dataset_fields.get('instrument_mfid')
    existing_instrument_mfid = ds.get('instrument_mfid') or (ds.get('instrument') or {}).get('unique_id')
    if instrument_mfid and not existing_instrument_mfid:
        assignment = get_client().datasets.assign_instrument(
            packet.unique_id, instrument_mfid=instrument_mfid
        )
        inst = getattr(assignment, 'instrument', None)
        if inst is not None:
            ds['instrument_mfid'] = inst.unique_id
            ds['instrument_id'] = inst.instrument_id
            ds['instrument_name'] = inst.instrument_name

    # link to any parsed samples
    for sample in packet.samples:
        logger.info(f'{sample=}')
        # read without mutating: the packet must survive a retry or a second push
        sample_parents = sample.get('parent_ids', [])
        link_to_dataset = sample.get('link_to_dataset', True)
        sample_fields = {k: v for k, v in sample.items()
                         if k not in ('parent_ids', 'link_to_dataset')}

        # get or create sample; re-ingesting the same file must not duplicate samples
        sql_sample = find_existing_sample(sample_fields)
        if sql_sample:
            logger.info(f'found existing sample {sql_sample}')
        else:
            sql_sample = get_client().samples.create(Sample(**_owner_ref_from_orcid(sample_fields)))
            logger.info(f'created new sample {sql_sample}')

        # link to dataset
        if link_to_dataset is True:
            get_client().datasets.link_sample(ds['unique_id'], sql_sample['unique_id'])

        # link to parents if listed
        for parent in sample_parents:
            get_client().samples.link(parent, sql_sample['unique_id'])

    # add children
    existing_children = {}
    # a child may name an earlier child as its parent, using the unique_id the ingestor assigned.
    # That id is only real once the child is created, and is discarded entirely when the child
    # turns out to already exist, so every parent_id is read through this map.
    resolved_ids = {}
    for child in packet.children:
        child_ds = child['dataset']
        child_md = child['scientific_metadata']
        parent_id = resolved_ids.get(child['parent_id'], child['parent_id'])
        sample_ids = child['sample_links']
        declared_id = child_ds.get('unique_id')

        # re-pushing the same file must not create a second set of children
        if parent_id not in existing_children:
            existing_children[parent_id] = {c['dataset_name']: c['unique_id']
                                            for c in get_client().datasets.list_children(parent_id)}

        found_dsid = existing_children[parent_id].get(child_ds['dataset_name'])
        if found_dsid:
            logger.info(f"child {child_ds['dataset_name']!r} already exists as {found_dsid}; skipping")
            if declared_id:
                resolved_ids[declared_id] = found_dsid
            continue

        child_files = child.get('files_to_upload', [])
        if skip_child_ingestion:
            resp = get_client().datasets.create(Dataset(**_owner_ref_from_orcid(child_ds)), child_md)
        else:
            resp = get_client().datasets.create(Dataset(**_owner_ref_from_orcid(child_ds)), child_md,
                                                files=child_files)
        child_dsid = resp['dataset_mfid']
        existing_children[parent_id][child_ds['dataset_name']] = child_dsid
        if declared_id:
            resolved_ids[declared_id] = child_dsid

        # link to run dataset
        get_client().datasets.link(parent_id, child_dsid)

        # link to thin film
        for sample_id in sample_ids:
            get_client().datasets.link_sample(child_dsid, sample_id)

        for thumbnail in child.get('thumbnails', []):
            try:
                get_client().datasets.add_thumbnail(child_dsid,
                                                    thumbnail['thumbnail'],
                                                    thumbnail['caption'])
            except Exception as err:
                logger.error(f"Failed to add child thumbnail with error {err}")

        if skip_child_ingestion:
            child_ingestion_class = child.get('ingestion_class')
            for path in (child_files or []):
                push_file(child_dsid, path, child_ingestion_class)


    # thumbnails
    existing_thumbnails = None
    for thumbnail in packet.thumbnails:
        try:
            existing_id = None
            if thumbnail.get('replace'):
                # a re-ingested file updates its earlier thumbnail instead of adding another;
                # thumbnail names are the captions, unique per file for ingestors that opt in
                if existing_thumbnails is None:
                    existing_thumbnails = {t['thumbnail_name']: t['id'] for t in
                                           get_client().datasets.get_thumbnails(packet.unique_id)}
                existing_id = existing_thumbnails.get(thumbnail['caption'])
            if existing_id is not None:
                logger.info(f"Replacing thumbnail image: {thumbnail['caption']=}")
                get_client().datasets.update_thumbnail(packet.unique_id, existing_id,
                                                       image=thumbnail['thumbnail'])
            else:
                logger.info(f"Adding thumbnail image: {thumbnail['caption']=}")
                get_client().datasets.add_thumbnail(packet.unique_id,
                                                    thumbnail['thumbnail'],
                                                    thumbnail['caption'])
        except Exception as err:
            logger.error(f"Failed to add thumbnail with error {err}")
    
    # keywords
    for kw in packet.keywords:
        try:
            get_client().datasets.add_keyword(packet.unique_id, kw)
        except Exception as err:
            logger.error(f"Failed to add keyword {kw} with error {err}")
    
    logger.info(f"Keyword addition complete Added these keywords: {packet.keywords}")

    # scientific metadata
    logger.info(f"Updating scientific metadata: {sorted(packet.scientific_metadata)}")
    res = get_client().datasets.update_scientific_metadata(packet.unique_id,
                                                           packet.scientific_metadata,
                                                           overwrite = False)

    logger.info("Scientific metadata update complete")

    # add file
    if include_file and packet.file_to_upload is None:
        logger.warning(f"include_file requested for {packet.unique_id} but the packet "
                       "carries no file_to_upload; skipping upload")
    elif include_file:
        push_file(packet.unique_id, packet.file_to_upload, packet.ingestion_class)

    return ds


    


def data_ingestion(dataset_to_process, dsid, ingestion_class=None, include_file = False, file_name=None):
    """Parse and push a file.

    Returns:
        tuple: (dataset, ingestion_class, supported). `supported` is False when no
            ingestor claimed the file; with include_file=True the file is still
            uploaded, so `dataset` may be non-None even then.
    """
    packet = parse(dataset_to_process, dsid, ingestion_class, cleanup=False, file_name=file_name)

    if packet is None:
        if not include_file:
            return (None, None, False)
        # no ingestor claimed the file, so nothing was parsed and no temp files exist,
        # but the file itself should still land in the dataset
        packet = IngestionPacket(unique_id=dsid,
                                 ingestion_class='',
                                 file_to_upload=dataset_to_process)
        return push_packet(packet, True), '', False

    try:
        return push_packet(packet, include_file), packet.ingestion_class, True
    finally:
        cleanup_tmp_files()



    
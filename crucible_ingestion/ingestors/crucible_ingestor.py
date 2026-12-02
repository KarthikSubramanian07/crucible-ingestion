import copy
import os
import shutil
from PIL import Image
from datetime import datetime as dt
from mfid import mfid
import logging
import json
from pathlib import Path
from typing import ClassVar, Optional
from crucible.models import Dataset

from ..utils import (build_b64_thumbnail,
                     EnhancedJSONEncoder,
                     deep_merge_skip_empty,
                     get_path,
                     prefer_parsed,
                     set_path)

from ..client import get_client

logger = logging.getLogger(__name__)

TMP_DIR = '/tmp/crucible_tmp_files'


def cleanup_tmp_files():
    shutil.rmtree(TMP_DIR, ignore_errors=True)


class CrucibleDatasetIngestor(Dataset):
    # Hints the API shows when suggesting an ingestor for a file (registry.capabilities());
    # is_file_supported alone decides whether a file is accepted.
    description: ClassVar[str | None] = None
    file_extensions: ClassVar[tuple[str, ...]] = ()

    ingestion_githash: str = os.environ.get("GITHASH")
    scientific_metadata: dict = {} 
    keywords: list = []
    acl: list = []
    associated_files: dict = {} 
    thumbnails: list = []
    samples: list = []
    children: list = []
    file_name: Optional[str] = None

    @property
    def match_name(self):
        """The name to classify/label this file by.

        file_to_upload is where the bytes actually live (opaque for new-style
        signed uploads); file_name, when given, is the original name with
        extension. Never use this for I/O.
        """
        return self.file_name or self.file_to_upload

    @property
    def ingestion_class(self):
        return type(self).__name__

    def is_file_supported(self):
        return True


    def setup_data(self):
        self.get_scientific_metadata()
        logger.info("getting scientific metadata complete")
        self.get_dataset_metadata()
        logger.info("getting dataset metadata complete")
        self.get_acl_information()
        logger.info("getting acl information complete")
        self.parse_batch()
        logger.info("parsing batch complete")
        self.parse_samples()
        logger.info("parsing samples complete")
        self.parse_children()
        logger.info("parsing children complete")
        # self.get_data_files()
        # logger.info("getting data files complete")
        self.get_thumbnails()
        logger.info("getting thumbnails complete")


    def cleanup(self):
        cleanup_tmp_files()


    def get_scientific_metadata(self):
        """
        Base function that gets called
        during setup_data() - should
        populate the metadata_dictionary
        of the object.
        """
        self.scientific_metadata = {}
    
    
    def parse_dataset_name(self):
        if self.dataset_name:
            return
        else:
            self.dataset_name = Path(self.match_name).name
            logger.info(f"{self.dataset_name=}")
            return
    

    def parse_file_timestamp(self):
        if self.timestamp:
            return
        else:
            file_ctime = os.path.getctime(self.file_to_upload)
            self.timestamp = dt.fromtimestamp(file_ctime).isoformat()
            logger.info(f"{self.timestamp=}")
            return


    def parse_instrument(self):
        if self.instrument_name:
            self.acl.append(self.instrument_name)


    def parse_measurement(self):
        """Subclasses override to set self.measurement."""
        pass


    def parse_data_type(self):
        """Default: mirror measurement. Subclasses may override."""
        if self.measurement:
            self.data_type = self.measurement


    def parse_keywords(self):
        kw_fields = [self.instrument_name, self.measurement, self.data_type, self.session_name]
        set_kw_fields = [k for k in kw_fields if k is not None]
        self.keywords += set_kw_fields
        self.keywords = list(set(self.keywords))
        logger.info(f"{self.keywords=}")
        return


    def get_dataset_metadata(self):
        """
        Base function that gets called
        during setup_data()
        should update unique_id, timestamp,
        dataset_name, data_format
        """
        if self.unique_id is None:
            self.unique_id = mfid()[0]
        
        if not self.data_format:
            self.data_format = self.match_name.split('.')[-1]

        self.parse_dataset_name()
        self.parse_file_timestamp()
        self.parse_instrument()
        self.parse_measurement()
        self.parse_data_type()
        self.parse_keywords()
        return


    def parse_batch(self):
        pass


    def parse_samples(self):
        pass
        
    def parse_children(self):
        pass
    
    def parse_orcid(self):
        if self.owner_orcid:
            return


    def parse_project_id(self):
        if self.project_id:
            return


    def get_acl_information(self):
        # OWNER
        self.parse_orcid()
        logger.info("parse orcid complete")
        if self.owner_orcid:
            self.acl.append(self.owner_orcid)

        
        # PROJECT
        self.parse_project_id()
        logger.info("parse project_id complete")
        if self.project_id:
            project = get_client().projects.get(self.project_id)
            if not project:
                raise ValueError(f"Project with ID '{self.project_id}' does not exist in the database.")
            else:
                self.project_id = project['project_id']
                self.acl.append(self.project_id)
                logger.info(f"Project info appended: {self.project_id}")


    def get_thumbnails(self):
        """
        Base function that gets called
        during setup_data() - should call
        self.add_thumbnail().
        """
        self.thumbnails = []
        return "get_thumbnails completed"


    def add_thumbnail(self, image: Image.Image, caption: str, size=(200,200), replace=False):
        """Attach a thumbnail to the packet.

        replace: on push, update the dataset's existing thumbnail with this caption instead
            of adding another, so re-ingesting a replaced file doesn't duplicate it. Only
            use it with a caption that is unique to the file.
        """
        tn = build_b64_thumbnail(image, size)
        entry = {"thumbnail": tn, 'caption': caption}
        if replace:
            entry['replace'] = True
        self.thumbnails += [entry]


    def owned_metadata_paths(self):
        """Scientific-metadata paths this ingestion owns, as tuples of keys.

        Values already on the dataset record normally win over parsed ones, so that
        what a person entered at creation is kept. For an owned path the fresh parse
        wins instead (empty parsed values still keep the record's), so re-ingesting a
        replaced or grown file updates what the previous ingestion of it wrote.
        Default: none.
        """
        return []


    def to_ig_from_sql(self, dataset_obj, sql_import_attr):

        for attr in sql_import_attr:
            if attr in dataset_obj.keys():
                if dataset_obj[attr] is None:
                    continue

                if dataset_obj[attr] == "":
                    continue

                if dataset_obj[attr] == 'unknown':
                    continue
                    
                if attr == "scientific_metadata":
                    if 'scientific_metadata' in dataset_obj[attr]:
                        existing_metadata = dataset_obj[attr]['scientific_metadata']
                    else:
                        # should be an empty dictionary; but just in case
                        existing_metadata = dataset_obj[attr]
                    # what this ingestor owns comes from the fresh parse, not the record
                    # copied, because the merge below edits nested dicts in place
                    owned = [(path, copy.deepcopy(get_path(self.scientific_metadata, path)))
                             for path in self.owned_metadata_paths()]
                    deep_merge_skip_empty(self.scientific_metadata, existing_metadata)
                    for path, parsed in owned:
                        if parsed is not None:
                            set_path(self.scientific_metadata, path,
                                     prefer_parsed(parsed, get_path(existing_metadata, path)))
                    continue

                if attr == "timestamp" and self.timestamp:
                    # The API defaults a dataset's SQL timestamp to "now" at creation,
                    # before this file is ever parsed. If the ingestor already derived a
                    # real timestamp from the file itself (e.g. ScopeFoundry's time_id),
                    # that's more trustworthy than the SQL placeholder - don't clobber it.
                    continue

                logger.info(f"setting {attr} to {dataset_obj[attr]} as set in sql")
                setattr(self, attr, dataset_obj[attr]) 
                
            else:
               continue


    def to_json_from_ig(self, jsonfile, sql_export_attr, allow_missing=False):
        export_metadata = {}
        for attr in sql_export_attr:
            if allow_missing and (not hasattr(self,attr)):
                logger.warning(f"# ============================================== {attr} is missing!!")
                continue    

            export_metadata[attr] = getattr(self, attr)
            
        export_metadata['thumbnails'] = [{"thumbnail": tn['thumbnail'], "caption": tn['caption']} for tn in self.thumbnails]

        with open(jsonfile, "w") as f:
            json.dump(export_metadata, f, cls = EnhancedJSONEncoder, indent = 4)






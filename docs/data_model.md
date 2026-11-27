
# Canonical Item Data Model

## 1. bronze_item_source

Purpose: Preserve original source item records without modification.

Grain: One row per original source item record.

Primary Key: source_record_id

Important fields:
- source_record_id
- source_system
- source_item_id
- source_row_number
- raw_description
- source_uom
- source_pack
- source_manufacturer
- source_mpn
- source_category
- purchase_quantity
- source_unit_price
- currency_code
- ingested_at
- source_extract_id

## 2. silver_item_standardized

Purpose: Store cleaned and standardized source item records.

Grain: One row per source record per
normalization version.

Primary Key: standardized_item_id

Foreign Key: source_record_id

Important fields:
- standardized_item_id
- source_record_id
- normalized_description
- normalized_manufacturer
- normalized_mpn
- normalized_category
- detected_language
- normalized_uom
- normalization_status
- normalization_version
- processed_at


## 3. item_attribute_value

Purpose: Store structured attributes extracted from standardized item records.

Grain: One standardized item per attribute per extraction version.

Primary Key: attribute_value_id

Foreign Key: standardized_item_id

Important fields:
- attribute_value_id
- standardized_item_id
- attribute_name
- attribute_value
- normalized_value
- data_type
- unit
- extraction_source
- extraction_method
- confidence_score
- attribute_status
- extracted_at

## 4. item_match_candidate

Purpose: Store potential Common Item matches and their evaluation evidence.

Grain: One standardized source item per candidate
Common Item per matching run.

Primary Key: candidate_id

Foreign Keys:
- standardized_item_id
- candidate_common_item_id

Important fields:
- candidate_id
- standardized_item_id
- candidate_common_item_id
- matching_run_id
- candidate_generation_method
- text_similarity_score
- attribute_match_score
- identifier_match_score
- overall_match_score
- attribute_comparison
- conflict_flags
- candidate_status
- decision_reason
- matching_rule_version
- generated_at

## 5. item_common_master

Purpose: Maintain unique organizational product identities.

Grain: One row per unique Common Item.

Primary Key: common_item_id

Important fields:
- common_item_id
- canonical_description
- item_type
- category_id
- family_id
- manufacturer
- mpn
- canonical_uom
- critical_attributes
- master_status
- created_at
- updated_at

## 6. item_crosswalk

Purpose: Map source records to organizational Common Items.

Grain: One source record per effective mapping period.

Primary Key: crosswalk_id

Foreign Keys:
- source_record_id
- common_item_id

Important fields:
- crosswalk_id
- source_record_id
- common_item_id
- mapping_status
- mapping_method
- mapping_confidence
- valid_from
- valid_to
- is_current
- approved_by
- approved_at
- created_at

## 7. item_relationship

Purpose: Store relationships between distinct Common Items.

Grain: One item pair per relationship type.

Primary Key: relationship_id

Foreign Keys:
- source_common_item_id
- target_common_item_id

Important fields:
- relationship_id
- source_common_item_id
- target_common_item_id
- relationship_type
- approval_status
- relationship_reason
- evidence_reference
- valid_from
- valid_to
- created_at

## 8. item_review_queue

Purpose: Manage unresolved matching decisions.

Grain: One unresolved review case.

Primary Key: review_id

Foreign Keys:
- source_record_id
- candidate_id

Important fields:
- review_id
- source_record_id
- candidate_id
- review_reason
- review_priority
- assigned_to
- review_status
- review_decision
- review_comments
- reviewed_at
- created_at

## 9. item_mapping_audit

Purpose: Preserve historical mapping changes.

Grain: One mapping change event.

Primary Key: audit_id

Foreign Keys:
- crosswalk_id
- source_record_id

Important fields:
- audit_id
- crosswalk_id
- source_record_id
- previous_common_item_id
- new_common_item_id
- previous_status
- new_status
- change_type
- change_reason
- changed_by
- changed_at
- rule_version

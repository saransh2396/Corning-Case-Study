
erDiagram

    bronze_item_source ||--o{ silver_item_standardized : "standardized as"
    silver_item_standardized ||--o{ item_attribute_value : "has attributes"
    silver_item_standardized ||--o{ item_match_candidate : "generates candidates"

    item_common_master ||--o{ item_match_candidate : "candidate for"

    bronze_item_source ||--o{ item_crosswalk : "mapped through"
    item_common_master ||--o{ item_crosswalk : "receives mappings"

    bronze_item_source ||--o{ item_review_queue : "requires review"
    item_match_candidate ||--o{ item_review_queue : "sent for review"

    item_common_master ||--o{ item_relationship : "source relationship"
    item_common_master ||--o{ item_relationship : "target relationship"

    bronze_item_source ||--o{ item_mapping_audit : "mapping history"
    item_crosswalk ||--o{ item_mapping_audit : "changes recorded"

    bronze_item_source {
        string source_record_id PK
        string source_system
        string source_item_id
        string raw_description
        string source_uom
        decimal source_pack
    }

    silver_item_standardized {
        string standardized_item_id PK
        string source_record_id FK
        string normalized_description
        string normalized_manufacturer
        string normalized_mpn
        string normalization_version
    }

    item_attribute_value {
        string attribute_value_id PK
        string standardized_item_id FK
        string attribute_name
        string normalized_value
        string unit
        decimal confidence_score
    }

    item_match_candidate {
        string candidate_id PK
        string standardized_item_id FK
        string candidate_common_item_id FK
        string matching_run_id
        decimal overall_match_score
        string candidate_status
    }

    item_common_master {
        string common_item_id PK
        string canonical_description
        string category_id
        string family_id
        string canonical_uom
        string master_status
    }

    item_crosswalk {
        string crosswalk_id PK
        string source_record_id FK
        string common_item_id FK
        string mapping_status
        date valid_from
        date valid_to
        boolean is_current
    }

    item_relationship {
        string relationship_id PK
        string source_common_item_id FK
        string target_common_item_id FK
        string relationship_type
        string approval_status
    }

    item_review_queue {
        string review_id PK
        string source_record_id FK
        string candidate_id FK
        string review_status
        string review_decision
    }

    item_mapping_audit {
        string audit_id PK
        string crosswalk_id FK
        string source_record_id FK
        string previous_common_item_id
        string new_common_item_id
        string change_type
    }

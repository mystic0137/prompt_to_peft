import logging
from src.config import TARGET_PER_CAT

logger = logging.getLogger(__name__)

def validate_category_distribution(
    df,
    column="BroadCategory",
    expected_per_class=TARGET_PER_CAT,
    expected_categories=None
):
    counts = df[column].value_counts()

    if expected_categories is not None:
        counts = counts.reindex(expected_categories, fill_value=0)

    if (counts == expected_per_class).all():
        logger.info("✅ Validation passed")
        return True

    logger.error(
        "❌ Validation failed\nExpected: %d each\nActual:\n%s",
        expected_per_class,
        counts.to_string()
    )
    return False
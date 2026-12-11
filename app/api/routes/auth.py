from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.security import get_current_user
from app.db.models import User
from app.schemas.documents import UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(user)


@router.get("/demo-users")
def demo_users(settings: Settings = Depends(get_settings)) -> dict:
    if not settings.demo_mode:
        from app.core.exceptions import NotFoundError

        raise NotFoundError("Demo mode is disabled.")
    users = [
        ("equity_analyst", "Equity Analyst", settings.demo_equity_key),
        ("esg_analyst", "ESG Analyst", settings.demo_esg_key),
        ("credit_analyst", "Credit Analyst", settings.demo_credit_key),
        ("administrator", "Administrator", settings.demo_admin_key),
    ]
    return {
        "note": "Demo credentials only. Disable DEMO_MODE outside local demos.",
        "users": [
            {"role": role, "label": label, "api_key": key}
            for role, label, key in users
            if key
        ],
    }

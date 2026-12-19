from typing import Optional

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import User


async def get_user_by_id(db: AsyncSession, user_id: int) -> Optional[User]:
    res = await db.execute(select(User).where(User.id == user_id))
    return res.scalar_one_or_none()


async def get_user_by_email_or_username(db: AsyncSession, identifier: str) -> Optional[User]:
    cleaned = identifier.strip().lower()
    res = await db.execute(
        select(User).where(
            or_(func.lower(User.email) == cleaned, func.lower(User.username) == cleaned)
        )
    )
    return res.scalar_one_or_none()


async def user_exists(db: AsyncSession, email: str, username: str) -> bool:
    res = await db.execute(
        select(User.id).where(
            or_(
                func.lower(User.email) == email.strip().lower(),
                func.lower(User.username) == username.strip().lower(),
            )
        )
    )
    return res.first() is not None


async def create_user(db: AsyncSession, email: str, username: str, hashed_password: str) -> User:
    user = User(
        email=email.strip().lower(),
        username=username.strip(),
        hashed_password=hashed_password,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user
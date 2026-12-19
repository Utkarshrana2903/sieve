from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.repositories.user_repo import (
    create_user,
    get_user_by_email_or_username,
    user_exists,
)
from backend.schemas import AuthTokenResponse, UserLoginRequest, UserPublic, UserRegisterRequest
from backend.security import create_access_token, hash_password, verify_password


async def register_user(db: AsyncSession, payload: UserRegisterRequest) -> AuthTokenResponse:
    if await user_exists(db, email=payload.email, username=payload.username):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with that email or username already exists",
        )

    user = await create_user(
        db=db,
        email=payload.email,
        username=payload.username,
        hashed_password=hash_password(payload.password),
    )
    token = create_access_token(user_id=user.id)
    return AuthTokenResponse(access_token=token, user=UserPublic.model_validate(user))


async def authenticate_user(db: AsyncSession, payload: UserLoginRequest) -> AuthTokenResponse:
    user = await get_user_by_email_or_username(db, payload.email_or_username)
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email/username or password",
        )
    token = create_access_token(user_id=user.id)
    return AuthTokenResponse(access_token=token, user=UserPublic.model_validate(user))
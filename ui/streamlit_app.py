import os
from collections import defaultdict

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
API_TIMEOUT_SECONDS = float(os.getenv("API_TIMEOUT_SECONDS", "30"))

st.set_page_config(page_title="Movie Review Moderation Demo", layout="wide")
st.title("Movie Review Platform — Moderation Demo")


def api_get(path: str, params: dict | None = None):
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=API_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict) -> requests.Response | None:
    try:
        return requests.post(
            f"{API_BASE_URL}{path}", json=payload, timeout=API_TIMEOUT_SECONDS
        )
    except requests.exceptions.Timeout:
        st.warning(
            f"The request timed out after {API_TIMEOUT_SECONDS:.0f}s. "
            "The backend may still have processed your submission—please click Refresh "
            "to check before submitting again to avoid duplicates."
        )
        return None
    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not connect to the moderation API at {API_BASE_URL}. "
            "Please verify the FastAPI backend is running."
        )
        return None
    except requests.exceptions.RequestException as exc:
        st.error(f"Request to moderation API failed: {exc}")
        return None


try:
    users = api_get("/users")
except Exception as exc:
    st.error(f"Could not connect to API at {API_BASE_URL}. Start FastAPI first.\n\nDetails: {exc}")
    st.stop()

user_by_label = {f"{u['username']} ({u['role']})": u for u in users}

with st.sidebar:
    page = st.radio("Page", ["Feed", "Moderator Queue"])
    selected_label = st.selectbox("Demo User", list(user_by_label.keys()))
    current_user = user_by_label[selected_label]
    if st.button("Refresh"):
        st.rerun()

    st.divider()
    if st.button("Reset Demo Database"):
        st.session_state["confirm_reset_db"] = True

    if st.session_state.get("confirm_reset_db"):
        st.warning(
            "Delete all submitted comments, replies, decisions, and user-created posts? "
            "Seed users and predefined demo posts will be preserved."
        )
        col_confirm, col_cancel = st.columns(2)
        with col_confirm:
            if st.button("Confirm Reset", key="confirm_reset_btn"):
                resp = api_post("/admin/reset-db", {"confirm": True})
                if resp is not None:
                    if resp.status_code >= 400:
                        st.error(resp.json().get("detail", resp.text))
                    else:
                        st.session_state["confirm_reset_db"] = False
                        st.success("Demo database has been reset.")
                        st.rerun()
        with col_cancel:
            if st.button("Cancel", key="cancel_reset_btn"):
                st.session_state["confirm_reset_db"] = False
                st.rerun()


ACTION_LABELS = {
    "allow": "Allowed",
    "remove": "Removed",
    "review": "Sent for Review",
    "block": "Blocked",
}


def _consume_clear_flag(widget_key: str) -> None:
    """Clear a widget's session_state value before it is instantiated."""
    if st.session_state.pop(f"_clear_{widget_key}", False):
        st.session_state[widget_key] = ""


def _format_moderation_badge(comment: dict) -> str:
    """Format moderation source, category, confidence (if any), and action from audit log."""
    source = comment.get("moderation_source")
    category = comment.get("moderation_category")
    action = comment.get("moderation_action")
    confidence = comment.get("moderation_confidence")

    if not source:
        return f"Status: {comment['status'].title()}"

    parts = [f"Source: {source}"]
    if category:
        parts.append(f"Category: {category.replace('_', ' ').title()}")
    if confidence is not None:
        parts.append(f"Confidence: {confidence * 100:.1f}%")
    if action:
        parts.append(f"Action: {ACTION_LABELS.get(action, action.title())}")
    return " | ".join(parts)


def render_comment_tree(post_id: int, comments: list[dict], parent_id=None, depth: int = 0):
    children_by_parent = defaultdict(list)
    for c in comments:
        children_by_parent[c["parent_id"]].append(c)

    for comment in children_by_parent.get(parent_id, []):
        indent = "&nbsp;" * (depth * 6)
        status = comment["status"]
        st.markdown(
            f"{indent}**{comment['author_username']}** `[{status}]`: {comment['body']}"
        )
        badge = _format_moderation_badge(comment)
        st.caption(f"{indent}{badge}")
        init_cat = comment.get("initial_classifier_category")
        init_conf = comment.get("initial_classifier_confidence")
        if init_cat:
            conf_str = f" ({init_conf * 100:.1f}%)" if init_conf is not None else ""
            st.caption(
                f"{indent}Initial MiniLM: {init_cat.replace('_', ' ').title()}{conf_str} → routed to Gemini"
            )
        if status in {"blocked", "removed", "review"} and comment.get("latest_reason"):
            st.caption(f"{indent}Moderation note: {comment['latest_reason']}")

        if status == "published":
            with st.expander(f"Reply to {comment['author_username']} (#{comment['id']})"):
                reply_key = f"reply_input_{post_id}_{comment['id']}"
                _consume_clear_flag(reply_key)
                reply_text = st.text_input(
                    "Reply",
                    key=reply_key,
                )
                if st.button("Post Reply", key=f"reply_btn_{post_id}_{comment['id']}"):
                    if reply_text.strip():
                        resp = api_post(
                            "/comments",
                            {
                                "post_id": post_id,
                                "author_id": current_user["id"],
                                "parent_id": comment["id"],
                                "body": reply_text.strip(),
                            },
                        )
                        if resp is not None:
                            if resp.status_code >= 400:
                                st.error(resp.json().get("detail", resp.text))
                            else:
                                st.session_state[f"_clear_{reply_key}"] = True
                                st.success("Reply submitted!")
                                st.rerun()

        render_comment_tree(post_id, comments, parent_id=comment["id"], depth=depth + 1)


if page == "Feed":
    st.header("Movie Reviews Feed")

    with st.expander("Create New Post"):
        post_title = st.text_input("Title")
        post_body = st.text_area("Review")
        if st.button("Publish Post"):
            if post_title.strip() and post_body.strip():
                resp = api_post(
                    "/posts",
                    {
                        "author_id": current_user["id"],
                        "title": post_title.strip(),
                        "body": post_body.strip(),
                    },
                )
                if resp is not None:
                    if resp.status_code >= 400:
                        st.error(resp.text)
                    else:
                        st.success("Post created!")
                        st.rerun()

    posts = api_get("/posts")
    for post in posts:
        with st.container(border=True):
            st.subheader(post["title"])
            st.caption(f"Posted by {post['author_username']}")
            st.write(post["body"])

            comments = api_get(
                f"/posts/{post['id']}/comments",
                params={"viewer_id": current_user["id"]},
            )
            st.markdown("**Comments**")
            if not comments:
                st.caption("No comments yet.")
            else:
                render_comment_tree(post["id"], comments)

            comment_key = f"comment_input_{post['id']}"
            _consume_clear_flag(comment_key)
            new_comment = st.text_input("Add a comment", key=comment_key)
            if st.button("Submit Comment", key=f"comment_btn_{post['id']}"):
                if new_comment.strip():
                    resp = api_post(
                        "/comments",
                        {
                            "post_id": post["id"],
                            "author_id": current_user["id"],
                            "body": new_comment.strip(),
                        },
                    )
                    if resp is not None:
                        if resp.status_code >= 400:
                            st.error(resp.json().get("detail", resp.text))
                        else:
                            st.session_state[f"_clear_{comment_key}"] = True
                            data = resp.json()
                            st.info(f"Comment submitted with status: {data['status']}")
                            st.rerun()

else:
    st.header("Moderator Review Queue")
    queue = api_get("/moderation/queue")
    if not queue:
        st.success("The review queue is empty.")
    else:
        for item in queue:
            with st.container(border=True):
                st.markdown(f"**Post:** {item['post_title']}")
                st.caption(item["post_body"])
                if item["parent_body"]:
                    st.markdown(f"**Parent comment:** {item['parent_body']}")
                st.markdown(
                    f"**Comment by {item['author_username']} (#{item['comment_id']}):** "
                    f"{item['comment_body']}"
                )
                st.markdown(
                    f"**Category:** `{item['category']}` — **Reason:** {item['reason']}"
                )

                mod_reason = st.text_input(
                    "Moderator reason",
                    value="Reviewed by moderator.",
                    key=f"mod_reason_{item['comment_id']}",
                )
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("Allow", key=f"allow_{item['comment_id']}"):
                        resp = api_post(
                            f"/moderation/queue/{item['comment_id']}/decision",
                            {
                                "moderator_id": current_user["id"],
                                "action": "allow",
                                "reason": mod_reason.strip() or "Allowed by moderator.",
                            },
                        )
                        if resp is not None:
                            if resp.status_code >= 400:
                                st.error(resp.text)
                            else:
                                st.rerun()
                with col2:
                    if st.button("Remove", key=f"remove_{item['comment_id']}"):
                        resp = api_post(
                            f"/moderation/queue/{item['comment_id']}/decision",
                            {
                                "moderator_id": current_user["id"],
                                "action": "remove",
                                "reason": mod_reason.strip() or "Removed by moderator.",
                            },
                        )
                        if resp is not None:
                            if resp.status_code >= 400:
                                st.error(resp.text)
                            else:
                                st.rerun()

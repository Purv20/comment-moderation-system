import os
from collections import defaultdict

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Movie Review Moderation Demo", layout="wide")
st.title("Movie Review Platform — Moderation Demo")


def api_get(path: str, params: dict | None = None):
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict):
    resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=10)
    return resp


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
        if comment.get("support_message"):
            st.info(comment["support_message"])
        elif status in {"blocked", "removed", "review"} and comment.get("latest_reason"):
            st.caption(f"{indent}Moderation note: {comment['latest_reason']}")

        if status == "published":
            with st.expander(f"Reply to {comment['author_username']} (#{comment['id']})"):
                reply_text = st.text_input(
                    "Reply",
                    key=f"reply_input_{post_id}_{comment['id']}",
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
                        if resp.status_code >= 400:
                            st.error(resp.json().get("detail", resp.text))
                        else:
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

            new_comment = st.text_input("Add a comment", key=f"comment_input_{post['id']}")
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
                    if resp.status_code >= 400:
                        st.error(resp.json().get("detail", resp.text))
                    else:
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
                if item["is_self_harm_risk"]:
                    st.error("PRIORITY: self_harm_risk")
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
                        if resp.status_code >= 400:
                            st.error(resp.text)
                        else:
                            st.rerun()

import asyncio
import os
import subprocess
import streamlit as st
from textwrap import dedent
from agno.agent import Agent
from agno.tools.mcp import MCPTools
from agno.models.ollama import Ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import json
import traceback

# ---------------------------
# Helper: Get available Ollama models
# ---------------------------

def get_local_ollama_models():
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, check=True
        )
        lines = result.stdout.strip().split("\n")[1:]  # skip header
        models = [line.split()[0] for line in lines if line.strip()]
        return models if models else ["llama3"]
    except Exception as e:
        st.warning(f"Could not fetch Ollama models: {e}")
        return ["llama3"]


# ---------------------------
# Streamlit Page Configuration
# ---------------------------
st.set_page_config(page_title="🐙 GitHub MCP + Ollama Agent", page_icon="🐙", layout="wide")

st.markdown("<h1 class='main-header'>🐙 GitHub MCP + Ollama</h1>", unsafe_allow_html=True)
st.markdown("Explore GitHub repositories with natural language using the Model Context Protocol and local Ollama models.")

# ---------------------------
# Sidebar: API Keys and Model Selection
# ---------------------------
with st.sidebar:
    st.header("🔑 Authentication")
    github_token = st.text_input(
        "GitHub Token", type="password",
        help="Create a token at https://github.com/settings/tokens (classic token with `repo` scope recommended)"
    )
    if github_token:
        os.environ["GITHUB_TOKEN"] = github_token

    st.markdown("---")
    st.header("🧠 Local Model")

    local_models = get_local_ollama_models()
    model_name = st.selectbox("Select Ollama Model", options=local_models, index=0)

    st.markdown("---")
    st.caption("💡 Tip: Ensure Ollama is installed and running locally.")

# ---------------------------
# Query Input Section
# ---------------------------
col1, col2 = st.columns([3, 1])
with col1:
    repo = st.text_input("Repository", value="avinash221988/tenant2", help="Format: owner/repo")
with col2:
    query_type = st.selectbox("Query Type", ["Issues", "Pull Requests", "Repository Activity", "Custom"])

if query_type == "Issues":
    query_template = f"Find issues labeled as bugs in {repo}"
elif query_type == "Pull Requests":
    query_template = f"Show me recent merged PRs in {repo}"
elif query_type == "Repository Activity":
    query_template = f"Analyze code quality trends in {repo}"
else:
    query_template = ""

query = st.text_area("Your Query", value=query_template, placeholder="What would you like to know about this repository?")

# ---------------------------
# Main async function
# ---------------------------
async def run_github_agent(message, model_name):
    if not os.getenv("GITHUB_TOKEN"):
        return "Error: GitHub token not provided"

    try:
        # Setup MCP GitHub server
        server_params = StdioServerParameters(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-github"],
            env={
                **os.environ,
                "GITHUB_TOKEN": os.getenv("GITHUB_TOKEN")
            }
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                # Initialize MCP tools
                mcp_tools = MCPTools(session=session)
                await mcp_tools.initialize()

                # Create Agent using LOCAL Ollama model
                agent = Agent(
                    model=Ollama(model_name),
                    tools=[mcp_tools],
                    instructions=dedent(f"""\
                        You are a GitHub assistant analyzing repository: {repo if 'repo' in locals() else ''}
                        
                        When searching for issues or PRs:
                        - Always provide a valid search query string
                        - Include repository context in your searches
                        - Handle API errors gracefully
                        
                        Available tools require proper parameters:
                        - search_issues needs a 'q' parameter with search terms
                        - list_issues needs valid repository owner/name
                        
                        Provide organized, concise insights using markdown formatting.
                    """),
                    markdown=True,
                    show_tool_calls=True,
                )

                # Run the query
                enhanced_message = f"Repository: {repo}\nQuery: {message}"
                response = await agent.arun(enhanced_message)
                return response.content
    except Exception as e:
        print("Exception in run_github_agent:", e)
        traceback.print_exc()
        return f"Error: {str(e)}"

# ---------------------------
# Run Button
# ---------------------------
if st.button("🚀 Run Query", type="primary", use_container_width=True):
    if not github_token:
        st.error("Please enter your GitHub token in the sidebar")
    elif not query:
        st.error("Please enter a query")
    else:
        with st.spinner(f"Analyzing GitHub repository using {model_name}..."):
            # Ensure repo is mentioned
            if repo and repo not in query:
                full_query = f"{query} in {repo}"
            else:
                full_query = query

            result = asyncio.run(run_github_agent(full_query, model_name))

        st.markdown("### Results")
        st.markdown(result)

# ---------------------------
# First-time user help
# ---------------------------
if 'result' not in locals():
    st.markdown(
        """<div class='info-box'>
        <h4>How to use this app:</h4>
        <ol>
            <li>Enter your GitHub token in the sidebar</li>
            <li>Select a local Ollama model (dropdown auto-lists installed models)</li>
            <li>Specify a repository (e.g., avinash221988/tenant2)</li>
            <li>Select a query type or write your own</li>
            <li>Click 'Run Query'</li>
        </ol>
        <p><strong>Requirements:</strong></p>
        <ul>
            <li>Ollama installed and running locally</li>
            <li>Node.js installed (for MCP GitHub server via npx)</li>
            <li>A valid GitHub token</li>
        </ul>
        </div>""", 
        unsafe_allow_html=True
    )

st.markdown("---")
st.write("Built with Streamlit, Agno, Ollama, and Model Context Protocol ❤️")

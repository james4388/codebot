import json
import os
import glob
import re
import asyncio
import yaml

class SkillsManager:
    def __init__(self, skills_dir="skills", logger=print):
        self.logger = logger
        self.skills_dir = skills_dir
        os.makedirs(self.skills_dir, exist_ok=True)

    async def load_all_skills(self):
        """Load all skills and return them as a list of dicts."""
        skills = []
        # glob is generally fast enough, but we can run the file IO in a thread
        def _read_files():
            local_skills = []
            for filepath in glob.glob(os.path.join(self.skills_dir, "*", "SKILL.md")):
                try:
                    with open(filepath, "r") as f:
                        content = f.read()
                        
                    title = "Untitled Skill"
                    description = "No description provided."
                    
                    if content.startswith('---'):
                        parts = content.split('---', 2)
                        if len(parts) >= 3:
                            yaml_content = parts[1]
                            try:
                                metadata = yaml.safe_load(yaml_content)
                                if metadata and isinstance(metadata, dict):
                                    title = metadata.get('name', title)
                                    description = metadata.get('description', description)
                            except yaml.YAMLError as e:
                                self.logger(f"Error parsing YAML in {filepath}: {e}")

                    local_skills.append({
                        "title": title,
                        "description": description,
                        "steps": content
                    })
                except Exception as e:
                    self.logger(f"Error loading skill {filepath}: {e}")
            return local_skills
            
        skills = await asyncio.to_thread(_read_files)
        return skills

    async def get_skills_context(self):
        """Format the available skills to provide to the LLM."""
        skills = await self.load_all_skills()
        if not skills:
            return "No prior skills available."
        
        context = "Available skills (Use the `load_skill` tool to view the detailed steps for a skill):\n"
        for i, skill in enumerate(skills):
            context += f"\n- {skill.get('title', 'Untitled')}: {skill.get('description', 'No description')}\n"
        return context

    async def get_skill_details(self, title):
        """Get the full steps for a specific skill by its title."""
        skills = await self.load_all_skills()
        for skill in skills:
            if skill.get('title', '').lower() == title.lower():
                return skill.get('steps', '')
        return f"Skill '{title}' not found."

    async def save_skill(self, title, description, steps):
        """Save a new skill as Markdown."""
        # Create a safe filename and directory
        safe_title = re.sub(r'[^a-z0-9]', '-', title.lower()).strip('-')
        skill_dir = os.path.join(self.skills_dir, safe_title)
        os.makedirs(skill_dir, exist_ok=True)
        filepath = os.path.join(skill_dir, "SKILL.md")
        
        # If 'steps' is already markdown string from the LLM, use it directly. 
        # If it's a list (legacy support), format it roughly.
        if isinstance(steps, list):
            steps = "\\n".join([f"- {json.dumps(s)}" for s in steps])
            
        content = f"---\nname: {safe_title}\ndescription: >-\n  {description}\n---\n\n# {title}\n\n## Steps\n{steps}\n"
        
        def _write():
            with open(filepath, "w") as f:
                f.write(content)
                
        await asyncio.to_thread(_write)
        return filepath

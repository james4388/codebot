import json
import os
import glob
import re

class SkillsManager:
    def __init__(self, skills_dir="skills"):
        self.logger = print
        self.skills_dir = skills_dir
        os.makedirs(self.skills_dir, exist_ok=True)

    def load_all_skills(self):
        """Load all skills and return them as a list of dicts."""
        skills = []
        for filepath in glob.glob(os.path.join(self.skills_dir, "*.json")):
            try:
                with open(filepath, "r") as f:
                    skill = json.load(f)
                    skills.append(skill)
            except Exception as e:
                self.logger(f"Error loading skill {filepath}: {e}")
        return skills

    def get_skills_context(self):
        """Format the available skills to provide to the LLM."""
        skills = self.load_all_skills()
        if not skills:
            return "No prior skills available."
        
        context = "Available skills (Use the `load_skill` tool to view the detailed steps for a skill):\n"
        for i, skill in enumerate(skills):
            context += f"\n- {skill.get('title', 'Untitled')}: {skill.get('description', 'No description')}\n"
        return context

    def get_skill_details(self, title):
        """Get the full steps for a specific skill by its title."""
        skills = self.load_all_skills()
        for skill in skills:
            if skill.get('title', '').lower() == title.lower():
                # Support both 'steps' and 'generalized_steps' keys
                steps = skill.get('steps') or skill.get('generalized_steps', [])
                return json.dumps(steps, indent=2)
        return f"Skill '{title}' not found."

    def save_skill(self, title, description, steps):
        """Save a new skill as JSON."""
        # Create a safe filename
        safe_title = re.sub(r'[^a-z0-9]', '_', title.lower())
        filename = f"{safe_title}.json"
        filepath = os.path.join(self.skills_dir, filename)
        
        # If no description is provided, the agent logic should auto-generate it 
        # before calling this function.
        skill = {
            "title": title,
            "description": description,
            "steps": steps
        }
        
        with open(filepath, "w") as f:
            json.dump(skill, f, indent=2)
        
        return filepath

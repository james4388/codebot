import os

async def run_offline_review(metrics_logger, prompt, model_id, base_url, logger):
    """
    Runs an LLM-as-a-judge review on the agent's trajectory and metrics.
    """
    logger("\n[bold yellow]Running offline LLM review...[/bold yellow]")
    try:
        import litellm
        summary_text = metrics_logger.get_trajectory_summary()
        messages = [
            {
                "role": "system", 
                "content": "You are a ruthless evaluator grading an autonomous agent. Given its compressed action trajectory and metrics, provide a short review and a score out of 10. Focus on identifying repeated mistakes, inefficiencies, hallucinations (especially fabricating visual evidence or inventing tool results), or incorrect tool usage. Penalize heavily (score < 5) if the agent marks a task complete without solid, non-hallucinated verification proof. Do NOT exceed 200 words."
            },
            {
                "role": "user", 
                "content": f"Task: {prompt}\n\nTrajectory:\n{summary_text}\n\nMetrics: {metrics_logger.tool_calls} tools used, {metrics_logger.errors_encountered} errors, {metrics_logger.human_interventions} interventions."
            }
        ]
        
        # Using acompletion since this is called from an async event loop
        response = await litellm.acompletion(
            model=model_id, 
            messages=messages, 
            api_base=base_url
        )
        
        review = response.choices[0].message.content
        logger(f"[bold magenta]--- LLM Judge Review ---\n{review}\n------------------------[/bold magenta]")
        
        with open(os.path.join("logs", f"review_{metrics_logger.session_id}.txt"), "w") as f:
            f.write(review)
            
    except Exception as e:
        logger(f"[bold red]Failed to run LLM judge: {e}[/bold red]")

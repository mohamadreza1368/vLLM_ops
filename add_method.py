import os

with open('app/db/repositories/logs.py', 'r', encoding='utf-8') as f:
    text = f.read()

new_method = """
    @staticmethod
    def get_model_distribution_for_key(api_key_id: int, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
        with get_db_connection(db_path) as db:
            rows = db.execute(
                '''
                SELECT
                    COALESCE(model, 'Unknown') AS model_name,
                    COUNT(*) AS count,
                    COALESCE(SUM(total_tokens), 0) AS tokens
                FROM request_logs
                WHERE api_key_id = ?
                GROUP BY model_name
                ORDER BY count DESC
                ''',
                (api_key_id,)
            ).fetchall()
            return [dict(r) for r in rows]
"""

if 'get_model_distribution_for_key' not in text:
    text += new_method
    with open('app/db/repositories/logs.py', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Added get_model_distribution_for_key")


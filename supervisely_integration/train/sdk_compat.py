from supervisely.api.team_api import TeamApi, TeamInfo, UsageInfo


# The SDK in this app's image builds UsageInfo from every key of the team's "usage" object,
# so a key added on the server (e.g. "maxModules") raises TypeError in api.team.get_info_by_id.
# Keep only the fields UsageInfo declares, as the SDK does since 6.73.486.
def _convert_json_info(self, info: dict, skip_missing=True) -> TeamInfo:
    res = super(TeamApi, self)._convert_json_info(info, skip_missing=skip_missing)
    res_dict = res._asdict()
    if isinstance(res_dict.get("usage"), dict):
        usage_dict = {f: res_dict["usage"].get(f) for f in UsageInfo._fields}
        res_dict["usage"] = UsageInfo(**usage_dict)
    return TeamInfo(**res_dict)


TeamApi._convert_json_info = _convert_json_info

package policy

import (
	"testing"

	"github.com/xiaoxiaoniu1/modelscope51-personal-agent/go-daemon/internal/types"
)

func TestDefaultPolicyAndTTL(t *testing.T) {
	e := NewEngine()
	for _, tag := range []string{"meeting.update", "incident.start", "urgent.alert", "meeting"} {
		want := types.RouteNotify
		if tag == "meeting" {
			want = types.RouteDigest
		}
		if got, rule := e.DecideRoute(types.MatterDelta{KindTag: tag}, 0); got != want || rule.PolicyRev != 1 {
			t.Errorf("%s: got %s rev %d", tag, got, rule.PolicyRev)
		}
	}
	until := int64(50)
	e.PushRule(types.PolicyRule{PolicyRev: 2, DefaultAction: types.RouteIgnore, ExpiresAtMs: &until})
	until = 40
	e.PushRule(types.PolicyRule{PolicyRev: 3, DefaultAction: types.RouteSilentRecord, ExpiresAtMs: &until})
	until = 0
	for _, tc := range []struct {
		at   int64
		rev  int
		want types.ActionRoute
	}{
		{40, 3, types.RouteSilentRecord},
		{41, 2, types.RouteIgnore},
		{50, 2, types.RouteIgnore},
		{51, 1, types.RouteDigest},
		{0, 1, types.RouteDigest},
	} {
		got, rule := e.DecideRoute(types.MatterDelta{}, tc.at)
		if got != tc.want || rule.PolicyRev != tc.rev {
			t.Errorf("at %d got %s rev %d, want %s rev %d", tc.at, got, rule.PolicyRev, tc.want, tc.rev)
		}
	}
}

func TestPolarity(t *testing.T) {
	for _, tc := range []struct {
		polarity, summary string
		want              types.ActionRoute
	}{
		{"failure", "失败", types.RouteNotify},
		{"failure", "并非失败", types.RouteDigest},
		{"failure", "没有 报错", types.RouteDigest},
		{"failure", "未通过", types.RouteDigest},
		{"failure", "无异常", types.RouteDigest},
		{"failure", "NOT failed", types.RouteDigest},
		{"failure", "no ERROR", types.RouteDigest},
		{"failure", "并非失败，随后超时", types.RouteNotify},
		{"failure", "失败，已恢复正常", types.RouteDigest},
		{"success", "测试通过", types.RouteNotify},
		{"success", "未通过", types.RouteDigest},
		{"success", "未测试通过", types.RouteDigest},
		{"success", "不是全部通过", types.RouteDigest},
		{"success", "无异常", types.RouteNotify},
		{"success", "NOT ALL PASSED", types.RouteDigest},
		{"success", "通过，但运行失败", types.RouteDigest},
		{"cancelled", "已作废", types.RouteNotify},
		{"cancelled", "取消后恢复", types.RouteDigest},
		{"changed", "改期", types.RouteNotify},
		{"changed", "无变化", types.RouteDigest},
	} {
		t.Run(tc.polarity+"/"+tc.summary, func(t *testing.T) {
			e := NewEngine()
			e.PushRule(types.PolicyRule{
				PolicyRev: 2, FocusKeywords: []string{"任务"},
				Exceptions: []types.PolicyException{
					{KindPrefix: "urgent.", Action: types.RouteNotify},
					{KindPrefix: "topic.ast", Action: types.RouteNotify, Keywords: []string{"任务"}, RequiredPolarity: tc.polarity},
				},
			})
			delta := types.MatterDelta{MatterKey: "任务", KindTag: "urgent.test", NewSummary: tc.summary}
			if got, _ := e.DecideRoute(delta, 0); got != tc.want {
				t.Errorf("got %s, want %s", got, tc.want)
			}
		})
	}
}

func TestTopicsAndScope(t *testing.T) {
	e := NewEngine()
	e.PushRule(types.PolicyRule{
		PolicyRev: 2, Scope: "local", FocusKeywords: []string{"面试", "列车", "会议", "系统升级", "看看看看"},
		ExcludedKeywords: []string{"周报"},
		Exceptions: []types.PolicyException{
			{KindPrefix: "topic.ast", Action: types.RouteNotify, Keywords: []string{"周报审核"}, ExcludeKeywords: []string{"推迟"}},
			{KindPrefix: "topic.ast", Action: types.RouteSilentRecord, Keywords: []string{"数据导出"}, RequiredPolarity: "changed"},
		},
	})
	for _, tc := range []struct {
		summary string
		want    types.ActionRoute
	}{
		{"下轮终面", types.RouteNotify},
		{"车次调整", types.RouteNotify},
		{"研讨会提前", types.RouteNotify},
		{"系统计划升级", types.RouteNotify},
		{"系统信息", types.RouteDigest},
		{"看看", types.RouteDigest},
		{"系统升级周报", types.RouteIgnore},
		{"周报审核", types.RouteNotify},
		{"周报审核推迟", types.RouteIgnore},
		{"导出", types.RouteSilentRecord},
	} {
		delta := types.MatterDelta{Scope: "local", NewSummary: tc.summary, ChangeKind: types.ChangeUpdated}
		if got, _ := e.DecideRoute(delta, 0); got != tc.want {
			t.Errorf("%s: got %s, want %s", tc.summary, got, tc.want)
		}
	}
	d := types.MatterDelta{Scope: "other", NewSummary: "周报"}
	if got, _ := e.DecideRoute(d, 0); got != types.RouteNotify {
		t.Errorf("out of scope: got %s", got)
	}
	for _, change := range []types.ChangeKind{types.ChangeUnchanged, types.ChangeNoiseFolded, types.ChangeStaleIgnored, types.ChangeConflict} {
		d.ChangeKind = change
		if got, _ := e.DecideRoute(d, 0); got != types.RouteIgnore {
			t.Errorf("%s: got %s", change, got)
		}
	}
}

func TestInitialRuleAndCustomCues(t *testing.T) {
	until := int64(10)
	initial := types.PolicyRule{PolicyRev: 7, Owner: "owner", ExpiresAtMs: &until,
		Exceptions: []types.PolicyException{{
			KindPrefix: "job.", Action: types.RouteNotify, RequiredPolarity: "failure",
			RequiredStatusCues: []string{"STOP+"}, ExcludedStatusCues: []string{"manual"},
		}},
	}
	e := NewEngine(&initial)
	initial.Exceptions[0].RequiredStatusCues[0] = "new"
	e.ActiveRule(1).Exceptions[0].ExcludedStatusCues[0] = "new"
	for summary, want := range map[string]types.ActionRoute{
		"stop+": types.RouteNotify, "stop+ manual": types.RouteDigest,
		"stop": types.RouteDigest, "failed": types.RouteDigest,
	} {
		if got, _ := e.DecideRoute(types.MatterDelta{KindTag: "job.end", NewSummary: summary}, 1); got != want {
			t.Errorf("%s: got %s, want %s", summary, got, want)
		}
	}
	if rule := e.ActiveRule(11); rule.PolicyRev != 6 || rule.Owner != "owner" {
		t.Fatalf("unexpected base after expiry: %+v", rule)
	}
}
